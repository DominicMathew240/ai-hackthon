# ---- Build Frontend ----
FROM node:22-alpine AS frontend-builder
WORKDIR /app

COPY package*.json ./
RUN npm ci

COPY . .
RUN npm run build


# ---- Production Runtime ----
FROM python:3.11-slim
WORKDIR /app

# System dependencies for scientific libs if needed, but wheel usually suffices.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Backend dependencies
COPY server/requirements.txt ./server/
RUN pip install --no-cache-dir -r server/requirements.txt

# Copy backend code
COPY server/ ./server/

# Copy frontend build
COPY --from=frontend-builder /app/dist ./dist

# Environment configuration
ENV PYTHONPATH=/app
ENV PORT=8000
EXPOSE 8000

# Start FastAPI server
CMD ["uvicorn", "server.main:app", "--host", "0.0.0.0", "--port", "8000"]
