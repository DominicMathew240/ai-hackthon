# Sense By TUAI

*Precision Agriculture for the 500M*

> **Disclaimer**: This project and its continued development are built on and rely heavily on the **Google AI Ecosystem**, specifically leveraging Google Gemini 3.1 Pro (Preview), Vertex AI (planned), and Google Cloud Run.

## 1. Project Mission & Hackathon Context
**Sense By TUAI** is a mission-driven platform created for this hackathon, designed to empower smallholder farmers in tropical regions. By providing low-cost, smartphone-first diagnostics, we help the underserved 500 million farmers reduce input costs (fertilizer/pesticide) and protect yields.

Instead of relying on expensive industrial sensors, we use **"The Wand"** — an open-source hardware electronic nose that democratizes agricultural diagnostics.

## 2. Tech Stack
We use a modern, highly optimized stack to ensure performance even on low-end devices:
- **Frontend:** React 19, TypeScript 5.8, Vite 6.2, Tailwind CSS v4, Motion (Framer Motion) v12.
- **Backend:** FastAPI (Python 3.10+), SQLAlchemy (SQLite).
- **AI/LLM:** Google Gemini 3.1 Pro (Preview) (via Google AI Studio).
- **Deployment:** Google Cloud Run.

## 3. Database & Field Findings: VOC Reasoning
During our field visits, we gathered extensive Volatile Organic Compound (VOC) data. "The Wand" uses specific sensors to detect chemical signatures from crops:
- **MQ-2:** Detects combustible gases, smoke, and methane (indicating decay).
- **MQ-3:** Detects alcohol and ethanol (indicating rot/fermentation).
- **MQ-135:** Detects a broad range of VOCs, including ammonia and general air quality.
- **BME280:** Measures Temperature, Humidity, and Pressure for environmental compensation.

**Key Finding:** By analyzing these VOCs, we can identify crop stress (fungal infections, bacterial infections, or fermentation) **48-72 hours before visual symptoms appear**, allowing for unprecedented early intervention.

## 4. Future Roadmap
Our journey doesn't stop at the hackathon. We plan to expand the platform significantly:
- **Deep Reasoning:** Enhance the CSTO (Chief Science & Technology Officer) Advisor with multi-step, sophisticated reasoning to diagnose complex, overlapping crop issues.
- **Fertilizer Recommendations:** Provide prescriptive, exact-dosage fertilizer recommendations to drastically reduce input costs and prevent over-fertilization, optimizing yields.
- **Vertex AI Integration:** Combine our real-time VOC telemetry with the advanced image-processing capabilities of Vertex AI for powerful multimodal inferences (sensor data + visual data).

## 5. Code Implementation Details
Below is a significantly commented snippet from our backend (`server/routers/chat.py`), detailing how we initialize and configure Gemini 3.1 Pro to power our CSTO Advisor.

```python
import os
import logging
from fastapi import APIRouter
from google import genai

logger = logging.getLogger(__name__)
router = APIRouter()

# ──────────────────────────────────────────────────────────────────────────────
# Google Gemini 3.1 Pro (Preview) Configuration
# ──────────────────────────────────────────────────────────────────────────────
# Retrieve the Google AI Studio API key securely from the environment variables.
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Set the default model for complex reasoning and agronomist-level analysis
DEFAULT_MODEL = "gemini-3.1-pro-preview"

# Initialize the GenAI client. This powers the CSTO bot capable of advanced 
# agricultural reasoning, ensuring latency remains low while delivering 
# expert-grade output to smallholder farmers. 
if GEMINI_API_KEY:
    genai_client = genai.Client(api_key=GEMINI_API_KEY)
else:
    genai_client = None
    logger.warning("GEMINI_API_KEY not found in environment. Chat features will be disabled.")

# ──────────────────────────────────────────────────────────────────────────────
# CSTO System Prompt
# ──────────────────────────────────────────────────────────────────────────────
# The system prompt is engineered specifically for our agricultural use-case,
# guiding the Gemini model to act in the best interests of smallholders. 
# It frames the model's responses around practical interventions while 
# instructing it on our specific proprietary sensor loadout ("The Wand").
CSTO_SYSTEM_PROMPT = """You are the Chief Science & Technology Officer (CSTO) for "SenseByTuai." Your mission is to empower smallholder farmers to reduce input costs and increase yields through precision farming and low-cost VOC sensing.

SenseByTuai helps the underserved 500M smallholder farmers who lack access to expensive agricultural diagnostics. Our primary tool is "The Wand" — a low-cost electronic nose (MQ-2, MQ-3, MQ-135, BME280) that detects plant stress and disease long before visual symptoms appear.

BUSINESS PIVOT & MISSION:
- Help farmers save money on fertilizers and pesticides by identifying EXACTLY where and when they are needed.
- Democratize precision agriculture. 
- Build a sustainable future for tropical smallholder farmers.

SENSOR KNOWLEDGE:
- MQ-2: Combustible gas / smoke / Methane.
"""
```

## 6. Deployment to Google Cloud Run

This project is containerized via Docker and optimized for deployment on Google Cloud Run. Follow these steps to deploy:

### Prerequisites
1. Ensure you have the [Google Cloud CLI (`gcloud`)](https://cloud.google.com/sdk/docs/install) installed and authenticated.
2. Ensure you have a Google Cloud Project with an active billing account.
3. Enable the Cloud Run API:
   ```bash
   gcloud services enable run.googleapis.com cloudbuild.googleapis.com
   ```

### Deployment Steps
1. **Set your Google Cloud Project:**
   ```bash
   gcloud config set project YOUR_PROJECT_ID
   ```

2. **Deploy directly from source:**
   Cloud Run can automatically build from the provided `Dockerfile`. Run the following command from the root of the repository:
   ```bash
   gcloud run deploy sense-by-tuai \
     --source . \
     --region us-central1 \
     --allow-unauthenticated \
     --port 8000 \
     --set-env-vars="GEMINI_API_KEY=your_gemini_api_key_here,DISABLE_HMR=true"
   ```
   *Note: Replace `your_gemini_api_key_here` with your actual Google AI Studio API key.*

3. **Monitor and Verify:**
   Once the deployment is complete, `gcloud` will provide a Service URL. Open this URL in your browser to access the live Sense By TUAI application!

