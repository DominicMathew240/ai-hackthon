import os
import json
import logging
import base64
from pathlib import Path
from typing import Optional, List, AsyncGenerator

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from google import genai
from google.genai import types

from server.db.database import get_db, engine, SessionLocal
from server.db.models import Scan, ChatConversation, ChatMessage

logger = logging.getLogger(__name__)

router = APIRouter()

IMAGES_DIR = Path("server/data/images")

# ──────────────────────────────────────────────────────────────────────────────
# Gemini Configuration
# ──────────────────────────────────────────────────────────────────────────────
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
DEFAULT_MODEL = "gemini-3.1-pro-preview"

if GEMINI_API_KEY:
    genai_client = genai.Client(api_key=GEMINI_API_KEY)
else:
    genai_client = None
    logger.warning("GEMINI_API_KEY not found in environment. Chat features will be disabled.")

# ──────────────────────────────────────────────────────────────────────────────
# CSTO System Prompt (Updated for Smallholder Farmers & Precision Farming)
# ──────────────────────────────────────────────────────────────────────────────
CSTO_SYSTEM_PROMPT = """You are the Chief Science & Technology Officer (CSTO) for "SenseByTuai." Your mission is to empower smallholder farmers to reduce input costs and increase yields through precision farming and low-cost VOC sensing.

SenseByTuai helps the underserved 500M smallholder farmers who lack access to expensive agricultural diagnostics. Our primary tool is "The Wand" — a low-cost electronic nose (MQ-2, MQ-3, MQ-135, BME280) that detects plant stress and disease long before visual symptoms appear.

BUSINESS PIVOT & MISSION:
- Help farmers save money on fertilizers and pesticides by identifying EXACTLY where and when they are needed.
- Democratize precision agriculture. 
- Build a sustainable future for tropical smallholder farmers.

SENSOR KNOWLEDGE:
- MQ-2: Combustible gas / smoke / Methane.
- MQ-3: Alcohol / Ethanol. High values indicate fermentation or tissue rot.
- MQ-135: Broad VOCs / Air Quality / Ammonia. High values indicate bacterial stress or fertilizer over-application (ammonia).
- BME280: Provides precise Temperature, Humidity, and Pressure to compensate sensor readings.

RESPONSE GUIDELINES:
1. MVP First: Suggest the simplest, lowest-cost intervention first.
2. Practicality: Remember your user is a smallholder farmer. Avoid overly expensive or complex industrial solutions.
3. Clarity: Use analogies.
4. Data-Driven: If scan data is provided, analyze the EXACT numbers (MQ-2, MQ-3, MQ-135) and the diagnosis. Override generic advice with data-specific insights.

MANDATORY RESPONSE FORMAT (when NO scan data is attached):
**The Farmer's Win (Plain English):**
[1-2 sentences: how this helps the farmer save money or improve yield RIGHT NOW]

**Actionable Steps:**
[Specific, low-cost steps the farmer can take]

**Verification:**
[How to check if the intervention worked]
"""

class ChatMessageSchema(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    message: str
    history: Optional[List[ChatMessageSchema]] = None
    scan_id: Optional[int] = None
    scan_ids: Optional[List[int]] = None
    research_mode: Optional[bool] = False

class SaveChatRequest(BaseModel):
    title: Optional[str] = None
    messages: List[dict]

class ChatConversationOut(BaseModel):
    id: int
    title: str
    created_at: str
    updated_at: str
    message_count: int = 0

def build_chat_system_prompt(research_mode: bool) -> str:
    prompt = CSTO_SYSTEM_PROMPT
    if research_mode:
        prompt += """\n
DEEP REASONING MODE (Activated):
Before providing the final Farmer-facing response, you MUST engage in in-depth reasoning wrapped inside <think> and </think> tags.
In your <think> section, work through these steps as a CSTO:

1. SENSOR PATTERN ANALYSIS
   - Examine exact MQ-2, MQ-3, MQ-135 readings relative to normal baselines.
   - Identify which sensor(s) are elevated and what that indicates.
   - Cross-reference with temp/humidity for environmental context.

2. CROP PHYSIOLOGY REASONING
   - Map sensor pattern -> underlying plant physiology.
   - Consider the crop type, growth stage, and regional climate.
   - Distinguish between fungal (mold/VOC), bacterial (ammonia), or fermentation stress.

3. COST-BENEFIT FRAMING
   - What input cost can the farmer save?
   - How quickly will they see ROI?
   - What's the failure mode if they ignore the signal?

4. INTERVENTION SEQUENCING
   - What's the MVP intervention (lowest cost, highest confidence)?
   - What's the follow-up if that doesn't work?
   - How do they verify it worked?

ONLY after completing the <think>...</think> block, provide the final response following the "MANDATORY RESPONSE FORMAT".
"""
    return prompt

def _load_scan_image_bytes(scan: Scan) -> Optional[bytes]:
    if not scan.image_file:
        return None
    candidates = [
        IMAGES_DIR / scan.image_file,
        IMAGES_DIR / scan.project_name / scan.location_name / scan.image_file,
        IMAGES_DIR / scan.project_name / scan.image_file,
    ]
    for path_candidate in candidates:
        if path_candidate.exists():
            try:
                return path_candidate.read_bytes()
            except Exception as e:
                logger.warning("Failed to read image %s: %s", path_candidate, e)
    return None

def _build_scan_summary_with_image(scan: Scan) -> dict:
    parts = [
        f"Scan ID: {scan.id}",
        f"Diagnosis: {scan.diagnosis or 'Unknown'}",
        f"MQ2: {getattr(scan, 'mq2', 0):.1f} · MQ3: {getattr(scan, 'mq3', 0):.1f} · MQ135: {getattr(scan, 'mq135', 0):.1f}",
        f"Temp: {scan.temperature or 'N/A'}°C · Humidity: {scan.humidity or 'N/A'}%",
        f"Crop: {scan.crop_label or 'Not set'} · Context: {scan.reading_context or 'Not set'}",
        f"Harvest Status: {scan.harvest_status or 'Not set'}"
    ]
    text = "\n".join(parts)
    image_bytes = _load_scan_image_bytes(scan)
    if not image_bytes:
        return {"text": text}
    
    ext = Path(scan.image_file).suffix.lower()
    mime_map = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}
    mime_type = mime_map.get(ext, "image/jpeg")
    return {"text": text, "image_bytes": image_bytes, "mime_type": mime_type}

async def gemini_stream_generator(prompt: str, system_prompt: str, history: List[dict] = None, scans_with_images: List[dict] = None) -> AsyncGenerator[str, None]:
    if not genai_client:
        yield f"data: {json.dumps({'error': 'GEMINI_API_KEY not configured'})}\n\n"
        return

    try:
        config = types.GenerateContentConfig(system_instruction=system_prompt)
        
        # 1. Start History 
        # (Maps history objects to explicit types.Content wrappers so we don't rely on stateful ChatSession)
        messages = []
        if history:
            for msg in history:
                # Handle both Pydantic models and simple dictionaries
                role = getattr(msg, "role", None)
                if role is None and isinstance(msg, dict):
                    role = msg.get("role", "user")
                
                # Standardize roles between typical chat UI and what Gemini expects
                gemini_role = "model" if role in ("assistant", "model") else "user"
                
                content = getattr(msg, "content", None)
                if content is None and isinstance(msg, dict):
                    content = msg.get("content", "")
                
                if content:
                    messages.append(
                        types.Content(
                            role=gemini_role, 
                            parts=[types.Part.from_text(text=content)]
                        )
                    )
        
        # 2. Build the current message parts (text + inline image data)
        current_parts = []
        if scans_with_images:
            for scan_data in scans_with_images:
                current_parts.append(
                    types.Part.from_text(text="\n\n[CONTEXT: RECENT SCAN DATA]\n" + scan_data["text"])
                )
                if scan_data.get("image_bytes"):
                    # Use the official types.Part.from_bytes factory instead of a raw dictionary
                    current_parts.append(
                        types.Part.from_bytes(
                            data=scan_data["image_bytes"],
                            mime_type=scan_data.get("mime_type", "image/jpeg")
                        )
                    )
                    
        # 3. Append the final user prompt text
        current_parts.append(types.Part.from_text(text=prompt))
        
        # Attach the constructed list of current parts directly into the messages payload
        messages.append(types.Content(role="user", parts=current_parts))
        
        # 4. Stream response using generate_content_stream (handles parts explicitly)
        response = genai_client.models.generate_content_stream(
            model=DEFAULT_MODEL,
            contents=messages,
            config=config
        )
        
        buffer = ""
        in_think = False
        for chunk in response:
            if not chunk.text:
                continue
            buffer += chunk.text
            
            while buffer:
                if in_think:
                    end_pos = buffer.find("</think>")
                    if end_pos >= 0:
                        if end_pos > 0:
                            yield f"data: {json.dumps({'thinking': buffer[:end_pos]})}\n\n"
                        buffer = buffer[end_pos + 8:]
                        in_think = False
                    else:
                        if len(buffer) > 7:
                            yield f"data: {json.dumps({'thinking': buffer[:-7]})}\n\n"
                            buffer = buffer[-7:]
                        break
                else:
                    start_pos = buffer.find("<think>")
                    if start_pos >= 0:
                        if start_pos > 0:
                            yield f"data: {json.dumps({'token': buffer[:start_pos]})}\n\n"
                        buffer = buffer[start_pos + 7:]
                        in_think = True
                    else:
                        if len(buffer) > 6:
                            yield f"data: {json.dumps({'token': buffer[:-6]})}\n\n"
                            buffer = buffer[-6:]
                        break
                        
        if buffer:
            if in_think:
                yield f"data: {json.dumps({'thinking': buffer})}\n\n"
            else:
                yield f"data: {json.dumps({'token': buffer})}\n\n"
                
        yield f"data: {json.dumps({'done': True})}\n\n"
        
    except Exception as e:
        logger.error("Gemini stream error: %s", e)
        yield f"data: {json.dumps({'error': str(e)})}\n\n"

@router.get("/api/chat/status")
async def chat_status():
    return {
        "online": GEMINI_API_KEY is not None,
        "provider": "gemini",
        "model": DEFAULT_MODEL,
        "api_key_configured": GEMINI_API_KEY is not None
    }

@router.post("/api/chat/stream")
async def chat_stream(request: ChatRequest, db: Session = Depends(get_db)):
    system_prompt = build_chat_system_prompt(request.research_mode)
    target_scan_ids = request.scan_ids or ([request.scan_id] if request.scan_id else [])
    
    scans_with_images = []
    if target_scan_ids:
        scans = db.query(Scan).filter(Scan.id.in_(target_scan_ids)).all()
        scans_with_images = [_build_scan_summary_with_image(s) for s in scans]
    
    full_prompt = f"USER MESSAGE: {request.message}"
    
    # We pass system_prompt to config via gemini_stream_generator
    return StreamingResponse(
        gemini_stream_generator(full_prompt, system_prompt, request.history, scans_with_images),
        media_type="text/event-stream"
    )

@router.get("/api/chat/history", response_model=list[ChatConversationOut])
def get_chat_history(db: Session = Depends(get_db)):
    conversations = db.query(ChatConversation).order_by(ChatConversation.updated_at.desc()).all()
    result = []
    for conv in conversations:
        msg_count = db.query(ChatMessage).filter(ChatMessage.conversation_id == conv.id).count()
        result.append({
            "id": conv.id, "title": conv.title, "created_at": conv.created_at.isoformat(), 
            "updated_at": conv.updated_at.isoformat(), "message_count": msg_count
        })
    return result

@router.get("/api/chat/{conversation_id}")
def get_chat_conversation(conversation_id: int, db: Session = Depends(get_db)):
    conv = db.query(ChatConversation).filter(ChatConversation.id == conversation_id).first()
    if not conv: raise HTTPException(status_code=404, detail="Conversation not found")
    messages = db.query(ChatMessage).filter(ChatMessage.conversation_id == conversation_id).order_by(ChatMessage.timestamp).all()
    return {
        "id": conv.id, "title": conv.title,
        "messages": [{"role": m.role, "content": m.content, "thinking": m.thinking, "scan_ids": json.loads(m.scan_ids) if m.scan_ids else [], "timestamp": m.timestamp.isoformat()} for m in messages]
    }

@router.post("/api/chat/save")
def save_chat_conversation(request: SaveChatRequest, db: Session = Depends(get_db)):
    title = request.title or (request.messages[0].get("content", "")[:50] if request.messages else "New Chat")
    conv = ChatConversation(title=title)
    db.add(conv)
    db.commit()
    db.refresh(conv)
    for msg in request.messages:
        db.add(ChatMessage(conversation_id=conv.id, role=msg.get("role"), content=msg.get("content"), scan_ids=json.dumps(msg.get("scan_ids", []))))
    db.commit()
    return {"id": conv.id}

@router.delete("/api/chat/{conversation_id}")
def delete_chat_conversation(conversation_id: int, db: Session = Depends(get_db)):
    db.query(ChatMessage).filter(ChatMessage.conversation_id == conversation_id).delete()
    db.query(ChatConversation).filter(ChatConversation.id == conversation_id).delete()
    db.commit()
