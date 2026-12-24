FROM python:3.12-slim

WORKDIR /app

# Install system dependencies needed by some Python wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first for better layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code, prompts, backend, Streamlit UI, and search indexes
COPY src/ ./src/
COPY prompts/ ./prompts/
COPY app.py ui.py ./
COPY chroma_db/ ./chroma_db/
COPY bm25_index.pkl ./bm25_index.pkl

EXPOSE 7860
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]