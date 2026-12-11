#!/usr/bin/env bash
curl -s http://localhost:8010/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer dummy" \
  -d '{
    "model": "qwen",
    "messages": [
      {"role": "user", "content": "Write a funny story about stupid language models"}
    ]
  }' | python -m json.tool --no-ensure-ascii
