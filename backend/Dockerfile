# FIX: port exposed, PyTorch pinned, reranker included, non-root user, health check

FROM python:3.13.15-slim

WORKDIR /app

# Install the dependencies first, so that a code change does not reinstall them
RUN pip install --no-cache-dir --upgrade pip

# CPU-only PyTorch (much smaller than the default GPU build)
RUN pip install --no-cache-dir torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Run as a normal user, not as root
RUN useradd --create-home appuser && chown appuser /app
USER appuser

# Download both models at build time: the embedding model and the reranker
ENV HF_HOME=/app/huggingface
RUN python -c "\
from sentence_transformers import CrossEncoder, SentenceTransformer; \
SentenceTransformer('HarishMaths/Hotel-Policy-Embedding', device='cpu'); \
CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', device='cpu')"

# Force offline mode at runtime so it uses the cached models
ENV TRANSFORMERS_OFFLINE=1
ENV HF_HUB_OFFLINE=1

# Copy the application and the FAISS index
COPY --chown=appuser . .

# The API listens on port 7860
EXPOSE 7860

# Docker marks the container healthy once the models are loaded and the API answers
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/health', timeout=4)"

# One worker (one copy of the models in memory) with 4 threads, so one slow answer
# does not block other users
CMD ["gunicorn", "-w", "1", "--threads", "4", "--timeout", "120", "-b", "0.0.0.0:7860", "app:rag_api"]
