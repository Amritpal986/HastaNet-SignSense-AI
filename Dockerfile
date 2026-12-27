FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=5050

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY UI_Sign_project/requirements.txt /app/UI_Sign_project/requirements.txt
RUN pip install --no-cache-dir -r /app/UI_Sign_project/requirements.txt

COPY pro1 /app/pro1
COPY UI_Sign_project /app/UI_Sign_project

WORKDIR /app/UI_Sign_project
EXPOSE 5050

CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT} --workers 1 --threads 4 --timeout 180 app:app"]

