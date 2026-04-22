# Sense By TUAI — Agent Guide (Gemini Edition)

This document is the canonical source of truth for AI coding agents working on the Sense By TUAI project. 

---

## 1. Project Mission: Precision for the 500M
**Sense By TUAI** is a mission-driven platform designed to empower smallholder farmers in tropical regions. By providing low-cost, smartphone-first diagnostics, we help the underserved 500M farmers reduce input costs (fertilizer/pesticide) and protect yields.

### Core Value Proposition
- **Reduce Input Costs:** Precision monitoring identifies exactly where and when resources are needed.
- **Democratized Diagnostics:** Replaces expensive industrial sensors with "The Wand" — an open-source hardware electronic nose.
- **Early Warning:** Detects plant stress (fungal, bacterial, fermentation) 48-72 hours before visual symptoms appear.

---

## 2. Updated Tech Stack
- **Frontend:** React 19, TypeScript 5.8, Vite 6.2, Tailwind CSS v4, Motion (Framer Motion) v12.
- **Backend:** FastAPI (Python 3.10+), SQLAlchemy (SQLite).
- **AI/LLM:** **Google Gemini 3.1 Pro (Preview)** (Replaced Ollama).
- **Deployment:** Cloud Run (Google AI Studio).

---

## 3. Architecture & Key Constraints

### Monolithic Frontend (`src/App.tsx`)
The primary logic, state, and UI orchestration live in a single ~3,000 line file. **Do not split into separate files unless explicitly asked.** Feature panels are modularized in `src/components/panels/`.

### Read-Only Mission Mode
To protect data integrity and focus on actual field use, **Simulation Mode is now view-only** for standard users. Standard simulation scans cannot be submitted to the backend unless `isExpertMode` is enabled or real hardware is connected.

### Data Flow (Gemini Integration)
- **CSTO Advisor:** Powered by `gemini-3.1-pro-preview`. The backend router (`server/routers/chat.py`) uses the `google-generativeai` SDK for streaming responses.
- **System Prompt:** Optimized for agricultural science and smallholder practicality.

---

## 4. Hardware: "The Wand"
- **MQ-2:** Combustible gas / Decay (Methane).
- **MQ-3:** Alcohol / Rot (Ethanol).
- **MQ-135:** Broad VOC / Air Quality / Ammonia.
- **BME280:** Temperature, Humidity, Pressure (used for environmental compensation).

---

## 5. Directory Layout

```
senseByTuai/
├── src/                          # React frontend
│   ├── App.tsx                   # Main orchestrator (Monolithic)
│   ├── pages/
│   │   ├── LandingPage.tsx       # New Farmer-focused Home
│   │   └── ChatAdvisor.tsx       # Gemini-powered Chat
│   └── components/               # Modular UI panels
├── server/                       # FastAPI backend
│   ├── routers/
│   │   └── chat.py               # Gemini SDK integration
│   └── ml/                       # V3 Diagnostic Pipeline
├── docs/                         # Implementation summaries (V3, Gold Standard)
└── AGENTS.md                     # This file
```

---

## 6. Development Workflow

### Environment Variables (.env)
- `GEMINI_API_KEY`: Required for CSTO Chat.
- `DISABLE_HMR=true`: Required for Cloud Run stability.

### Commands
- `npm run dev`: Start frontend (Port 3000).
- `npm run server`: Start FastAPI backend (Port 8000).
- `npm run lint`: Type-check code.

---

## 7. Security (Aikido First)
All code changes MUST pass an **Aikido security scan** (`aikido_full_scan`). Fix all findings before finalizing.

*Last updated: April 2026*
