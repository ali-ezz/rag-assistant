FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r /app/backend/requirements.txt
# Build the vector index into the image (it is not stored in Git).
COPY scripts/build_vector_store.py /app/scripts/build_vector_store.py
COPY data/source_documents /app/data/source_documents
RUN python scripts/build_vector_store.py --reset
COPY backend /app/backend

EXPOSE 8000
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]

