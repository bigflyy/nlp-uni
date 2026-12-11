# Лабораторная 7: асоциальный Linux-хейтер

[lab07.py](lab07.py) - консольный чат на LangChain: психотерапевт "лечит" собеседника от любви к Linux, а агенты за
сценой проверяют его слова по Википедии.

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python lab07.py
```

Ключ DeepSeek - в переменной окружения `DEEPSEEK_API_KEY` или строкой `DEEPSEEK_API_KEY=...` в файле `.env` рядом с
`lab07.py`. Пустая строка или `выход` - конец сеанса.

Агенты: Оркестратор, Исследователь, Критик, Учёт вопросов, Психотерапевт (писатель), Редактор. Примеры диалогов -
в [test_runs/](test_runs/).
