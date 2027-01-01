FROM python:3.11-slim

WORKDIR /app

# 编译 llama.cpp（CPU）与运行时依赖；不含 PyTorch
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake git curl ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ARG LLAMA_CPP_REF=master
RUN git clone --depth 1 --branch ${LLAMA_CPP_REF} \
      https://github.com/ggml-org/llama.cpp.git /tmp/llama.cpp \
    && cmake -S /tmp/llama.cpp -B /tmp/llama.cpp/build \
      -DCMAKE_BUILD_TYPE=Release -DGGML_BLAS=OFF -DLLAMA_BUILD_TESTS=OFF \
      -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON \
    && cmake --build /tmp/llama.cpp/build --target llama-server -j2 \
    && mkdir -p /app/bin \
    && cp /tmp/llama.cpp/build/bin/llama-server /app/bin/llama-server \
    && rm -rf /tmp/llama.cpp

COPY app.py /app/app.py
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

ENV LLAMA_SERVER=/app/bin/llama-server \
    MODEL_PATH=/app/models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
    LLAMA_PORT=8081 \
    MAX_TOKENS=256 \
    CTX_SIZE=2048 \
    MODEL_REPO=Qwen/Qwen2.5-0.5B-Instruct-GGUF \
    MODEL_FILE=qwen2.5-0.5b-instruct-q4_k_m.gguf

EXPOSE 7860
CMD ["python", "/app/app.py"]
