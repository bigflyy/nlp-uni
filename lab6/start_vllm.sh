#!/usr/bin/env bash
# Образ собирается один раз: docker build -t lab6-vllm lab6

# Git Bash на Windows иначе переписывает пути /root/... в аргументах docker.
export MSYS_NO_PATHCONV=1

docker run --rm --name vllm \
  --gpus all --ipc=host -p 8010:8000 \
  -v vllm-hf-cache:/root/.cache/huggingface \
  lab6-vllm \
  --model cyankiwi/Qwen3.5-4B-AWQ-4bit \
  --served-model-name qwen \
  --language-model-only \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.85 \
  --max-num-seqs 4 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3
