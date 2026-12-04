FROM python:3.11-slim

WORKDIR /app

# Create non-root user (required by Hugging Face Spaces & industry security)
RUN useradd -m -u 1000 user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1

COPY requirements-prod.txt .
RUN pip install --no-cache-dir -r requirements-prod.txt

COPY --chown=user:user app/ ./app/
COPY --chown=user:user ui/ ./ui/
COPY --chown=user:user scripts/fetch_onnx_only.py ./scripts/fetch_onnx_only.py
COPY --chown=user:user start.sh ./start.sh
RUN chmod +x start.sh && mkdir -p models/onnx && chown -R user:user /app

USER user
EXPOSE 7860

CMD ["./start.sh"]
