FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
# Build the synthetic dataset and the vector index into the image
RUN python data/generate_synthetic.py \
 && python pipeline/features.py \
 && python pipeline/index_rag.py

EXPOSE 7862 8000
CMD ["python", "app.py"]
