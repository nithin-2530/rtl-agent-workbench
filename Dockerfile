FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    iverilog \
    yosys \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY benchmarks ./benchmarks
COPY kb ./kb
COPY static ./static
COPY eval ./eval

ENV WORKBENCH_DB_PATH=/app/data/workbench.db
ENV LLM_PROVIDER=local
EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
