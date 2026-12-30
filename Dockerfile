FROM python:3.13-slim

WORKDIR /app

RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV API_URL=http://127.0.0.1:8000

EXPOSE 10000

CMD ["sh", "-c", "uvicorn api:app --host 127.0.0.1 --port 8000 & exec streamlit run app.py --server.address 0.0.0.0 --server.port ${PORT:-10000} --server.headless true"]
