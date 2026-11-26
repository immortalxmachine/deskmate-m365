# One image for both the API and the Streamlit UI (compose picks the command).
FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

# CPU-only torch keeps the image ~1 GB smaller than the default CUDA build.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements-ci.txt requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY deskmate ./deskmate
COPY ui ./ui
COPY eval ./eval
COPY data/raw ./data/raw
COPY data/sources.json ./data/sources.json

# Build the FAISS index at image build time so containers start fast.
RUN python -m deskmate.ingest.build_index

EXPOSE 8010 8510
CMD ["uvicorn", "deskmate.api.main:app", "--host", "0.0.0.0", "--port", "8010"]
