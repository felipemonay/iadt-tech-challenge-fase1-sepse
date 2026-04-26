# syntax=docker/dockerfile:1.7
# ─── Base ────────────────────────────────────────────────────────────────
FROM python:3.13-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /work

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libgomp1 \
        curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# ─── Notebook (Jupyter para reprodução do treino e EDA) ─────────────────────
FROM base AS notebook
COPY . .
EXPOSE 8888
CMD ["jupyter", "notebook", \
     "--ip=0.0.0.0", "--port=8888", \
     "--no-browser", "--allow-root", \
     "--NotebookApp.token=''", "--NotebookApp.password=''"]

# ─── Serve (API REST de inferência — alvo padrão para produção) ───────────────
FROM base AS serve
COPY src/ ./src/
COPY model_xgb_sepsis.joblib ./model_xgb_sepsis.joblib

# Usuário não-root
RUN useradd --create-home --shell /bin/bash app && chown -R app:app /work
USER app

ENV PYTHONPATH=/work/src
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl --fail http://localhost:8000/health || exit 1

CMD ["uvicorn", "tc_sepse.api:app", "--host", "0.0.0.0", "--port", "8000"]
