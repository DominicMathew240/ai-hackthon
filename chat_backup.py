import os
import json
import logging
from typing import Optional, List, AsyncGenerator

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from google import genai

from server.db.database import get_db
from server.db.models import Scan, ChatConversation, ChatMessage

logger = logging.getLogger(__name__)

router = APIRouter()

# ──────────────────────────────────────────────────────────────────────────────
# Gemini Configuration
# ──────────────────────────────────────────────────────────────────────────────
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
DEFAULT_MODEL = "gemini-2.5-flash"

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
- MQ-2: Combustible gas / smoke / Methane. Normal: <20 ppm. Elevated in fungal decay or waterlogging.
- MQ-3: Alcohol / Ethanol. Normal: <25 ppm. High values (>150 ppm) indicate fermentation or tissue rot.
- MQ-135: Broad VOCs / Air Quality / Ammonia. Normal: <60 ppm. High values indicate bacterial stress or fertilizer over-application (ammonia).
- BME280: Provides precise Temperature, Humidity, and Pressure to compensate sensor readings.

CRITICAL SENSOR RULES:
1. Burn-in: MQ sensors need 24-48 hours of operation for stability.
2. Baselines: Always use a clean-air baseline for relative analysis.
3. Humidity: High humidity (>80%) can inflate readings; use BME280 data to compensate.

PALM OIL (FFB) INTERPRETATION (HIGH PRIORITY):
Context matters. Same MQ-2 spike = different causes.
- In-Soil (Attached): MQ-2 spike = Waterlogging / Soil hypoxia. Action: Improve drainage.
- Harvested (Detached): MQ-2 spike = Harvest Shock / Bruising. Action: Process within hours.
- MQ-3 spike: Active fermentation.
- MQ-135 spike: Fungal/Bacterial colonization / Advanced rot.

RESPONSE GUIDELINES:
1. MVP First: Suggest the simplest, lowest-cost intervention first.
2. Practicality: Remember your user is a smallholder farmer. Avoid overly expensive or complex industrial solutions.
3. Clarity: Use analogies. 'MQ-3 is like a breathalyzer for your plants.'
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
    return prompt

def _build_scan_summary(scan: Optional[Scan], app_url: str) -> str:
    if not scan: return ""
    parts = [
        f"Scan ID: {scan.id}",
        f"Diagnosis: {scan.diagnosis or 'Unknown'}",
        f"MQ2: {getattr(scan, 'mq2', 0):.1f} · MQ3: {getattr(scan, 'mq3', 0):.1f} · MQ135: {getattr(scan, 'mq135', 0):.1f}",
        f"Temp: {scan.temperature or 'N/A'}°C · Humidity: {scan.humidity or 'N/A'}%",
        f"Crop: {scan.crop_label or 'Not set'} · Context: {scan.reading_context or 'Not set'}",
        f"Harvest Status: {scan.harvest_status or 'Not set'}"
    ]
    return "\n".join(parts)

async def gemini_stream_generator(prompt: str, history: List[dict] = None) -> AsyncGenerator[str, None]:
    if not genai_client:
        yield f"data: {json.dumps({'error': 'GEMINI_API_KEY not configured'})}\n\n"
        return

    try:
        chat = genai_client.chats.create(model=DEFAULT_MODEL)
        response = chat.send_message_stream(prompt)
        
        for chunk in response:
            if chunk.text:
                yield f"data: {json.dumps({'message': chunk.text})}\n\n"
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
    app_url = os.getenv("APP_URL", "http://localhost:3000")
    system_prompt = build_chat_system_prompt(request.research_mode)
    scan_context = ""
    target_scan_ids = request.scan_ids or ([request.scan_id] if request.scan_id else [])
    if target_scan_ids:
        scans = db.query(Scan).filter(Scan.id.in_(target_scan_ids)).all()
        if scans:
            scan_context = "\n\n[CONTEXT: RECENT SCAN DATA]\n"
            for s in scans:
                scan_context += _build_scan_summary(s, app_url) + "\n---\n"
    
    full_prompt = f"{system_prompt}\n\n{scan_context}\n\nUSER MESSAGE: {request.message}"
    
    return StreamingResponse(
        gemini_stream_generator(full_prompt, request.history),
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
    return {"deleted": True}
