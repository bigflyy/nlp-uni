"""Разговор с благочестивым ботом: пишешь вопрос - получаешь ответ, и так по очереди.

Процессор тот же, что в lab05.py. Каждый вопрос подаётся модели как есть, без прошлых ответов
(маленькая модель иначе повторяла свой прошлый ответ). Пустая строка или "/exit" - выход.

Запуск:
    python chat.py                              # Qwen3-8B в 4 битах (unsloth/Qwen3-8B-bnb-4bit), карта 8 ГБ
    python chat.py --model Qwen/Qwen3-8B        # полная Qwen3-8B, нужна карта ~17 ГБ
    python chat.py --model Qwen/Qwen3-1.7B      # маленькая модель, быстрее
"""
import argparse
import sys

from transformers import AutoTokenizer, TextStreamer

from lab05 import PiousProcessor, chat_inputs, eos_ids_of, generate, load_model


# Загружает модель и отвечает на вопросы по очереди, пока не введена пустая строка или "/exit".
def main():
    parser = argparse.ArgumentParser(description="Разговор с благочестивым ботом")
    parser.add_argument("--model", default="unsloth/Qwen3-8B-bnb-4bit")
    parser.add_argument("--max-new-tokens", type=int, default=700)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    print(f"Загружаю {args.model}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = load_model(args.model)
    eos_ids = eos_ids_of(model, tokenizer)
    # TextStreamer печатает ответ по мере генерации, а не после конца.
    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    print('Готово. Пиши вопрос, пустая строка или "/exit" - выход.\n')
    seed = 0
    while True:
        try:
            question = input("Ты: ").strip()
        except EOFError:
            break
        if not question or question == "/exit":
            break
        inputs = chat_inputs(tokenizer, question, model.device)
        processor = PiousProcessor(tokenizer, inputs.input_ids.shape[1], eos_ids, args.max_new_tokens)
        print("Бот: ", end="", flush=True)
        generate(model, tokenizer, inputs, processor, seed, args.max_new_tokens, streamer)
        print()
        # Зерно случайности меняется, чтобы на одинаковые вопросы приходили разные ответы.
        seed += 1


if __name__ == "__main__":
    main()
