FROM python:3.12-slim

WORKDIR /app

# Install system dependencies needed by some Python wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first for better layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code, prompts, backend, and Streamlit UI
COPY src/ ./src/
COPY prompts/ ./prompts/
COPY app.py ui.py ./

# EXPOSE 8000 8501

# # Default command (overridden per service in docker-compose.yml)
# CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]

EXPOSE 7860
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]