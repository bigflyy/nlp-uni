# torchcodec в этом образе собрана под CUDA 13 и роняет vLLM при запуске; нам она не нужна (только текст).
FROM vllm/vllm-openai:v0.32.0-cu129
RUN pip uninstall -y torchcodec
