# Лабораторная 6: консольный чат с моделью из vLLM (OpenAI API), у которой есть тул fetch_url.

import requests
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

VLLM_URL = "http://localhost:8010/v1"
MODEL_NAME = "qwen"

# Целая страница не поместится в контекст модели, поэтому отдаём только её начало.
MAX_PAGE_CHARS = 8000

MAX_TOOL_ROUNDS = 5

TEXT_TYPE_MARKERS = ("text/", "html", "json", "xml", "javascript")

SYSTEM_PROMPT = (
    "Ты полезный ассистент с доступом к интернету через тул fetch_url. "
    "Если пользователь даёт ссылку или для ответа нужны свежие данные из сети, "
    "вызови fetch_url с полным адресом страницы и ответь по её содержимому. "
    "Отвечай на языке пользователя."
)


@tool(description="Fetches the page by the requested URL and returns its content as a string.")
def fetch_url(url: str) -> str:
    # Без User-Agent многие сайты отказывают в запросе.
    response = requests.get(url, timeout=20, headers={"User-Agent": "lab06-fetch-tool/1.0"})
    content_type = response.headers.get("Content-Type", "").lower()
    if content_type and not any(marker in content_type for marker in TEXT_TYPE_MARKERS):
        return (
            f"По адресу {url} лежит бинарный файл ({content_type}), а не текстовая страница, "
            "поэтому прочитать его нельзя. Подумай ещё раз хорошенько: повторный запрос этого "
            "же адреса даст тот же результат. Найди текстовую страницу с нужными сведениями "
            "или честно скажи пользователю, что этот файл прочитать не удалось."
        )
    return response.text[:MAX_PAGE_CHARS]


def answer(model, history):
    for _ in range(MAX_TOOL_ROUNDS):
        reply = model.invoke(history)
        history.append(reply)
        if not reply.tool_calls:
            return reply.content

        # По tool_call_id модель понимает, на какой её вызов пришёл этот результат.
        for call in reply.tool_calls:
            print(f"  [тул] fetch_url({call['args']})")
            history.append(ToolMessage(fetch_url.invoke(call["args"]), tool_call_id=call["id"]))
    return "(лимит вызовов тула исчерпан)"


def main():
    # Ключ vLLM не проверяет, но клиент OpenAI без него не запускается.
    model = ChatOpenAI(base_url=VLLM_URL, api_key="dummy", model=MODEL_NAME, temperature=0.3)
    model = model.bind_tools([fetch_url])

    history = [SystemMessage(SYSTEM_PROMPT)]
    print("Чат с локальной моделью. Пустая строка или 'выход' - завершить.")
    while True:
        question = input("\nВы: ").strip()
        if question.lower() in ("", "выход", "exit"):
            break
        turn_start = len(history)
        history.append(HumanMessage(question))
        # Неудачный ход убираем из истории, иначе следующий запрос уйдёт с недоделанным вызовом тула.
        try:
            print(f"\nМодель: {answer(model, history)}")
        except Exception as error:
            del history[turn_start:]
            print(f"\nОшибка: {error}")


if __name__ == "__main__":
    main()
