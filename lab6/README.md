# Лабораторная 6: клиент для локальной модели с тулом

Qwen3.5-4B (4 бита) работает в vLLM в Docker и доступна по OpenAI API на порту 8010.
`lab06.py` - консольный чат на LangChain с тулом `fetch_url`: тул отдаёт модели HTML страницы
(первые 8000 символов), а на бинарный Content-Type просит подумать ещё раз хорошенько.

```bash
docker build -t lab6-vllm lab6     # образ vLLM, один раз
bash lab6/start_vllm.sh            # сервер
bash lab6/curl_test.sh             # проверка через curl
pip install -r lab6/requirements.txt
python lab6/lab06.py               # чат
```

Запуски в `results/`: ответ curl, вызов тула (версия ядра с kernel.org) и ссылка на PDF (бинарный файл).
