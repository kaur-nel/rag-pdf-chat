FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app
RUN useradd --create-home --uid 1000 app && chown app:app /app

# CPU-only torch first, so the pin in requirements.txt is already satisfied
# and pip does not pull the much larger GPU build. Keep the two versions equal.
RUN pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

USER app
RUN mkdir -p /app/chroma_db

# bake the models into the image; names come from the config file
COPY --chown=app:app configs configs
COPY --chown=app:app src src
RUN python -c "from rag.config import load_config; \
from rag.embeddings import SentenceTransformerEmbedder as E; \
from rag.rerank import CrossEncoderReranker as R; \
from rag.tokens import make_token_counter as T; \
c = load_config(); \
E(c.embeddings.model_name, c.embeddings.max_seq_length); \
R(c.retrieval.reranker_model); \
T(c.embeddings.model_name)"

COPY --chown=app:app .streamlit .streamlit
ENV HF_HUB_OFFLINE=1

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4)"

CMD ["python", "-m", "streamlit", "run", "src/rag/ui_app.py", "--server.address=0.0.0.0", "--server.port=8501"]