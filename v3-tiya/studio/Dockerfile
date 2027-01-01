FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
      curl ca-certificates unzip libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# llama.cpp 预编译 CPU 二进制（不含 PyTorch）
ARG LLAMA_CPP_VERSION=b4515
RUN curl -fsSL -o /tmp/llama.zip \
      "https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_CPP_VERSION}/llama-${LLAMA_CPP_VERSION}-bin-ubuntu-x64.zip" \
    && mkdir -p /app/bin \
    && unzip -j /tmp/llama.zip 'build/bin/llama-server' -d /app/bin \
    && chmod +x /app/bin/llama-server \
    && rm /tmp/llama.zip

COPY app.py /app/app.py
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

ENV LLAMA_SERVER=/app/bin/llama-server \
    MODEL_PATH=/app/models/qwen2.5-0.5b-q4_k_m.gguf \
    LLAMA_PORT=8081 \
    MAX_TOKENS=256 \
    CTX_SIZE=2048

EXPOSE 7860
CMD ["python", "/app/app.py"]
