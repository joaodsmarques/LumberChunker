FROM python:3.12-slim
WORKDIR /app
COPY lumberchunker ./lumberchunker
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN useradd --create-home app && mkdir /data && chown app:app /data
USER app
EXPOSE 5050
CMD ["python", "-m", "lumberchunker", "serve", "--host", "0.0.0.0", "--data-dir", "/data"]
