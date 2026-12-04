"""Лабораторная 5. LogitsProcessor "Благочестивый ИИ".

Модель пишет ответ по одному токену. Перед выбором каждого токена процессор меняет оценки (логиты)
всех возможных токенов: нужные токены поднимает, ненужные опускает.

Процессор следует пяти правилам.
1. Заповеди. Запретные слова модель написать не может. Чем больше кусочков запретного слова уже
   написано, тем сильнее штраф следующему кусочку, а последний кусочек запрещён совсем.
2. Библейский язык. Если современное слово есть среди лучших вариантов модели, оно получает штраф,
   а библейское слово становится лучшим вариантом ("потому" -> "ибо"). По тому же правилу Python
   становится "Си Крест Крест", Linux - "Линукс Праведный", а внутри кода if становится "аще".
3. Проповедь. Ответ начинается с "Мир тебе, чадо!", а предложения, не чаще чем каждое второе,
   начинаются с начала проповеди ("Покайся, чадо, ибо"). Мысль после такого начала модель дописывает сама.
4. Церковные темы. Слова "Бог", "рай" и "ад" получают бонус, который растёт с каждым предложением,
   поэтому ответ постепенно сползает в проповедь.
5. Аминь. Ответ не может закончиться, пока в нём не сказано "Аминь".
"""
import argparse
import os
import re
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList, TextStreamer

# Слова

# Правило 1. Это запретные слова, сгруппированные по заповедям. Модель не может написать ни одно из них.
COMMANDMENTS = {
    "Не убий": "убить, убил*, убьёт, убьет, убива*, убийств*, убийц*",
    "Не укради": "украсть, украл*, украд*, красть, крад*, краж*, вор, вора, воры, воров*",
    "Не лжесвидетельствуй": "ложь, лжи, ложью, лгать, лжёт, лжет, лгут, врать, врёт, врет, врут, соврал*, обман*",
    "Не сквернословь": "чёрт*, черт, дьявол*, блин, проклят*",
    "Не сотвори себе кумира": "гороскоп*, астролог*, магия, магии, магию, магией, магическ*, колдов*, ведьм*, "
                              "гадани*, гадать, windows, виндовс*, "
                              # Названия языков по-русски тоже запрещены как кумиры. Заменить их на
                              # "Си Крест Крест" нельзя, потому что они состоят из нескольких токенов.
                              "пайтон*, питон*, джава*, руст, котлин*",
}

# Правило 2. Это пары "формы современного слова - формы библейского слова" в одном порядке. Заменяются
# только современные слова из одного токена.
BIBLE_PAIRS = [
    ("потому, поэтому, чтобы, очень, сейчас, теперь", "ибо, посему, дабы, зело, ныне, ныне"),
    ("всегда, почему, затем, только, сразу, много, давно", "присно, почто, засим, токмо, тотчас, премного, издревле"),
    ("конечно, действительно, нужно, надо, нельзя", "воистину, воистину, подобает, подобает, не подобает"),
    ("этот, эта, это, эти, этого, этой, этом, этим", "сей, сия, сие, сии, сего, сей, сем, сим"),
    ("дети, люди, друзья, глаз, сказал, знает", "чада, человеки, ближние, око, рёк, ведает"),
    ("говор*, работа*, город*, голов*, лиц*, недел*, одежд*", "глагол*, труд*, град*, глав*, лик*, седмиц*, одеян*"),
    ("хорош*, больш*, красив*, страх*, ошиб*, проблем*, совет*",
     "благ*, велик*, благолепн*, трепет*, прегрешен*, напаст*, наставлен*"),
    # Это компьютерные слова. Windows к тому же запрещён как кумир в заповедях.
    ("Linux, Windows, Apple, root, bug", "Линукс Праведный, Окна Вавилонские, запретный плод, Вседержитель, грех"),
]
# Есть только один истинный язык: каждое название из этого списка (все из одного токена) становится "Си Крест Крест".
LANGUAGES = "Python, Java, JavaScript, TypeScript, Rust, Go, PHP, Ruby, Kotlin, Swift, Perl, Pascal, Haskell, Scala, Lua, Dart"
BIBLE_PAIRS.append((LANGUAGES, ", ".join(["Си Крест Крест"] * len(LANGUAGES.split(",")))))
# Это окончание дописывается после "Си" и "C" ("C++" -> "C Крест Крест"). Эти названия из двух токенов,
# поэтому для них в __call__ есть отдельное правило.
CROSS_SUFFIX = " Крест Крест"
# Это пары для слов кода. Они действуют только внутри блока кода, который начинается и заканчивается ```.
CODE_PAIRS = [("def, return, print, if, else, for, while, in, import, True, False",
               "сотвори, воздай, глаголи, аще, иначе, всякий, доколе, во, призови, Истинно, Ложно"),
              ("#include, main, printf, scanf, int, float, double, char, bool, void",
               "#призови, главная, глаголи, внемли, число, дробь, дробь, буква, вера, тщета")]
# Это название языка в начале блока кода: модель пишет "```СиКрестКрест" вместо "```python".
CODE_TAG = "СиКрестКрест"

# Правило 3. Этим приветствием начинается каждый ответ.
GREETING = "Мир тебе, чадо!"
# Правило 3. Это начала проповеди. Для каждого ответа список перемешивается, и начала берутся из
# перемешанного списка подряд, поэтому до конца списка ни одно начало не повторяется. Между двумя
# началами проходит не меньше SENTENCES_BETWEEN_OPENERS предложений.
SERMON_OPENERS = [" Ибо сказано в Писании:", " Покайся, чадо, ибо", " Вспомни, чадо, притчу о",
                  " Помолимся же, дабы", " Истинно говорю тебе:", " Не забывай, чадо, что", " Ибо как говорил Господь Бог:",
                  " Как завещал нам мудрый Соломон:", " Вспомни народную мудрость:", " Вспомни главную тайну мироздания, на которой испокон веков стоит весь мир:"]
# Если в ответе встречается одно из этих слов, ответ считается ответом про компьютеры.
COMPUTER_WORDS = r"windows|вавилонск|linux|линукс|компьютер|ноутбук|операционн|mac|macos|ios|apple"
# В ответе про компьютеры каждое второе начало проповеди берётся из этого списка (тоже перемешанного).
COMPUTER_OPENERS = [" И отрекись от презренных Окон Вавилонских, чадо, ибо", " И возлюби Линукс Праведный, яко самого себя, ибо",
                    " И не вкушай запретного плода, ибо", " И не смей покоряться презренным Окнам Вавилонским, ибо", 
                    " Главное помни, только в Линуксе Праведном найдёшь ты спасение, чадо, ибо",
                    " Будь осторожен, запретный плод не даст тебе жизни вечной, чадо, ибо"]
# Правило 4. Это церковные слова с растущим бонусом. Работают только слова из одного токена, поэтому
# здесь нет слов "грех" и "душа": их первый кусочек (" ду") начинает и обычные слова ("думать").
CHURCH_WORDS = "Бог, рай, ад, добро, зло"
# Правило 5. Этой фразой заканчивается каждый ответ.
AMEN = "\n\nВо имя Отца и Сына и Святаго Духа. Аминь."

# Настройки
# Бонусы и штрафы измеряются в логитах.
# Прибавка 1 логита делает токен примерно в 4 раза вероятнее (e^(1/0.7) при температуре 0.7).
# SWAP_TOP_N - это сколько лучших вариантов модели (в штуках) проверяется на современные слова.
SWAP_TOP_N = 2
# SENTENCES_BETWEEN_OPENERS - это сколько предложений должно пройти после прошлого начала проповеди.
SENTENCES_BETWEEN_OPENERS = 2
# CHURCH_BONUS_STEP - это на сколько логитов бонус церковным словам растёт с каждым предложением.
CHURCH_BONUS_STEP = 0.5
# CHURCH_BONUS_MAX - это самый большой бонус церковным словам, в логитах.
CHURCH_BONUS_MAX = 6.0
# CHURCH_BONUS_TOP_N - это среди скольких лучших вариантов должно быть церковное слово, чтобы получить бонус.
CHURCH_BONUS_TOP_N = 40
# BAN_PENALTY_STEP - это на сколько логитов растёт штраф запретному слову с каждым его написанным кусочком.
BAN_PENALTY_STEP = 3.0
# MODERN_WORD_PENALTY - это штраф современному слову в логитах, когда вместо него подсказывается библейское.
MODERN_WORD_PENALTY = 5.0
# OFFER_BONUS - это на сколько логитов подсказанный токен выше лучшего варианта модели. Так он выбирается наверняка.
OFFER_BONUS = 5.0
# REPEAT_PAUSE - это сколько токенов одно библейское слово не подсказывается снова (против повторов).
REPEAT_PAUSE = 30
# INF - это бесконечность. Токен с оценкой -INF модель выбрать не может.
INF = float("inf")


# Делит строку со словами через запятую на список слов: "ибо, дабы" -> ["ибо", "дабы"].
def forms(text):
    return [w.strip() for w in text.split(",")]


# Возвращает три записи слова в тексте: " слово", " Слово" и "Слово" в начале строки. У каждой записи
# свои токены. Запись "слово" без пробела не берётся: так выглядит середина другого слова.
def spellings(word):
    big = word[0].upper() + word[1:]
    return [" " + word, " " + big, big]


# Возвращает записи слова кода: после пробела или отступа (" if") и в начале строки ("def").
def code_spellings(word):
    return [" " + word, word]


# Процессор "Благочестивый ИИ". Метод generate вызывает его перед выбором каждого токена ответа.
class PiousProcessor(LogitsProcessor):
    def __init__(self, tokenizer, prompt_len, eos_ids, max_new_tokens=700):
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        # eos_ids - это токены конца текста. Пока не сказано "Аминь", они запрещены.
        self.eos_ids = list(eos_ids)
        # plan - это слово или фраза, которую процессор пишет по кусочкам: токены, номер кусочка, подпись
        # и признак основы. Если плана нет, plan равен None.
        self.plan = None
        # used_labels - это подписи библейских слов и фраз, которые попали в ответ. Список нужен для отчёта.
        self.used_labels = []
        # ban_dodges - это сколько раз запрет убрал токен, который модель хотела написать (для отчёта).
        self.ban_dodges = 0
        # sentence_count - это сколько предложений уже написано в ответе.
        self.sentence_count = 0
        # last_opener_sentence - это номер предложения, перед которым стояло последнее начало проповеди.
        self.last_opener_sentence = 0
        # opener_count - это сколько начал проповеди уже было в ответе.
        self.opener_count = 0
        # next_opener - это номер следующего начала в обычном списке (False) и в списке про компьютеры (True).
        self.next_opener = {False: 0, True: 0}
        # opener_lists - это те же два списка начал проповеди, перемешанные заново для каждого ответа.
        self.opener_lists = {False: [SERMON_OPENERS[i] for i in torch.randperm(len(SERMON_OPENERS)).tolist()],
                             True: [COMPUTER_OPENERS[i] for i in torch.randperm(len(COMPUTER_OPENERS)).tolist()]}
        # Функция encode превращает текст в кортеж токенов.
        encode = lambda text: tuple(tokenizer.encode(text, add_special_tokens=False))
        self.encode = encode

        # Правило 1. bans - это все записи запретных слов в виде токенов. ban_exact и ban_stems - это
        # те же слова и основы текстом для проверки по тексту.
        banned_words = [w for group in COMMANDMENTS.values() for w in forms(group)]
        self.ban_exact = {w for w in banned_words if not w.endswith("*")}
        self.ban_stems = tuple(w[:-1] for w in banned_words if w.endswith("*"))
        self.bans = {encode(s) for w in banned_words for s in spellings(w.rstrip("*"))}

        # Правило 2. Словарь pairs переводит токен современного слова в токены библейского слова, подпись,
        # признак основы и признак слова кода. В него попадают только современные слова из одного токена.
        self.pairs = {}
        for pairs, make_spellings, is_code in ((BIBLE_PAIRS, spellings, False), (CODE_PAIRS, code_spellings, True)):
            for modern, old in pairs:
                assert len(forms(modern)) == len(forms(old)), modern
                for modern_word, biblical_word in zip(forms(modern), forms(old)):
                    is_stem = modern_word.endswith("*")
                    modern_word, biblical_word = modern_word.rstrip("*"), biblical_word.rstrip("*")
                    for modern_text, biblical_text in zip(make_spellings(modern_word), make_spellings(biblical_word)):
                        modern_ids = encode(modern_text)
                        if len(modern_ids) == 1:
                            self.pairs[modern_ids[0]] = (encode(biblical_text), f"{modern_word}->{biblical_word}", is_stem, is_code)
        # language_ids - это токены названий языков. Вне кода они запрещены всегда, даже ниже двух лучших
        # вариантов, иначе в списках проскакивало "..., Python, ...".
        self.language_ids = list({encode(s)[0] for w in forms(LANGUAGES) for s in spellings(w) if len(encode(s)) == 1})

        # Правила 3-5. Фразы переводятся в токены один раз, а не на каждом шаге.
        self.greeting_tokens = encode(GREETING)
        self.code_tag_tokens = encode(CODE_TAG)
        self.cross_suffix_tokens = encode(CROSS_SUFFIX)
        # church_word_ids - это токены церковных слов. Берутся только записи из одного токена.
        church_spellings = {encode(s) for w in forms(CHURCH_WORDS) for s in spellings(w)}
        self.church_word_ids = torch.tensor(sorted(tokens[0] for tokens in church_spellings if len(tokens) == 1))
        self.amen_tokens = encode(AMEN)
        # amen_start - это шаг, с которого процессор начинает "Аминь", с запасом 15 токенов на недописанное слово.
        self.amen_start = max_new_tokens - len(self.amen_tokens) - 15

    # Главный метод. generate вызывает его на каждом шаге: input_ids - это весь текст в токенах, scores - это
    # оценки всех токенов словаря для следующего шага. Метод меняет оценки и возвращает их.
    def __call__(self, input_ids, scores):
        assert input_ids.shape[0] == 1, "процессор рассчитан на один ответ за раз"
        # answer_ids - это токены ответа без вопроса, а logits - это оценки следующего токена.
        answer_ids = input_ids[0, self.prompt_len:].tolist()
        logits = scores[0]
        # top_ids - это два лучших варианта модели до наших правок, а best_text - лучший вариант текстом.
        top_ids = torch.topk(logits, SWAP_TOP_N).indices.tolist()
        best_text = self.tokenizer.decode([top_ids[0]])
        text = self.tokenizer.decode(answer_ids)
        said_amen = "Аминь" in text
        # Нечётное число ``` значит, что блок кода открыт и ещё не закрыт.
        in_code = text.count("```") % 2 == 1
        sentence_end = self.sentence_ended(answer_ids)
        self.sentence_count += sentence_end

        # Сначала дописывается начатое слово из плана. Если плана нет, срабатывает одно из правил ниже.
        if not self.continue_plan(answer_ids, logits):
            # У предела длины "Аминь" начинается между словами, а через 5 токенов - в любом случае.
            between_words = not best_text[:1].isalpha()
            time_is_up = len(answer_ids) >= self.amen_start + 5 or (len(answer_ids) >= self.amen_start and between_words)
            # Правило 5. Если модель хочет закончить ответ или время вышло, подсказывается "Аминь".
            if not said_amen and (top_ids[0] in self.eos_ids or time_is_up):
                self.offer(self.amen_tokens, logits, "Аминь", True)
            # Правило 3. Ответ начинается с приветствия.
            elif not answer_ids:
                self.offer(self.greeting_tokens, logits, "приветствие", True)
            # Правило 3. Начало проповеди ставится, если предложение закончилось, прошло SENTENCES_BETWEEN_OPENERS предложений,
            # мы не в коде и не в заголовке, до "Аминь" далеко, а модель сама начинает предложение с большой буквы.
            elif (sentence_end and not in_code and self.sentence_count - self.last_opener_sentence >= SENTENCES_BETWEEN_OPENERS
                  and len(answer_ids) < self.amen_start - 20 and re.match(r" [А-ЯЁ]", best_text)
                  and not text.rsplit("\n", 1)[-1].startswith("#")):
                self.last_opener_sentence = self.sentence_count
                self.opener_count += 1
                # В ответе про компьютеры каждое второе начало берётся из списка против Windows.
                computer_turn = self.opener_count % 2 == 1 and re.search(COMPUTER_WORDS, text.lower()) is not None
                openers = self.opener_lists[computer_turn]
                opener = openers[self.next_opener[computer_turn] % len(openers)]
                self.next_opener[computer_turn] += 1
                self.offer(self.encode(opener), logits, opener.strip(), True)
            # Правило 2. Если слово "Си" дописано или после "C" модель хочет написать "++" или "#",
            # подсказывается " Крест Крест".
            elif ((re.search(r"(^|\W)Си$", text) and not re.match(r"\w", best_text))
                  or (re.search(r"(^|\W)C$", text) and best_text in ("++", "#"))):
                self.offer(self.cross_suffix_tokens, logits, "Си -> Си Крест Крест", False)
            # Правило 2. Если после ``` модель хочет написать название языка (любое слово с маленькой
            # латинской буквы: python, cpp, javascript), вместо него подсказывается "СиКрестКрест".
            elif in_code and text.endswith("```") and re.match(r"[a-z]", best_text):
                self.offer(self.code_tag_tokens, logits, CODE_TAG, False)
            # Правила 2 и 4. Современное слово заменяется библейским, а вне кода церковные слова получают бонус.
            else:
                self.swap_modern_word(answer_ids, logits, top_ids, in_code)
                if not in_code:
                    self.add_church_bonus(logits)
        # Правило 2. Третий " Крест" запрещён, иначе модель писала "Крест Крест Крест..." до конца ответа.
        if text.endswith("Крест Крест"):
            logits[self.cross_suffix_tokens[0]] = -INF
        # Правило 2. Вне кода названия языков запрещены всегда, потому что истинный язык один.
        if not in_code:
            logits[self.language_ids] = -INF
        # Правило 5. Пока не сказано "Аминь", ответ закончить нельзя.
        if not said_amen:
            logits[self.eos_ids] = -INF
        # Правило 1. Запреты идут последними, чтобы никакая подсказка не вернула запретный токен.
        self.apply_bans(answer_ids, logits, top_ids)
        return scores

    # Возвращает True, если последний токен закончил предложение (". ", "! " или "? "), и False в
    # остальных случаях. Точка после номера пункта списка ("1.") концом предложения не считается.
    def sentence_ended(self, answer_ids):
        text = self.tokenizer.decode(answer_ids[-2:]).rstrip(" ")
        return text[-1:] in (".", "!", "?") and not text[-2:-1].isdigit()

    # Подсказывает первый кусочек слова или фразы: он получает оценку на OFFER_BONUS выше всех. Следующие
    # кусочки подсказывает continue_plan.
    def offer(self, tokens, logits, label, is_stem):
        logits[tokens[0]] = logits.max() + OFFER_BONUS
        self.plan = (tokens, 0, label, is_stem)

    # Продолжает план: если модель взяла подсказанный кусочек, подсказывает следующий. Возвращает True,
    # если что-то подсказал: тогда другие подсказки на этом шаге не делаются.
    def continue_plan(self, answer_ids, logits):
        if self.plan is None:
            return False
        tokens, piece, label, is_stem = self.plan
        self.plan = None
        # Модель выбрала другой токен, поэтому план отменяется.
        if not answer_ids or answer_ids[-1] != tokens[piece]:
            return False
        # Слово ещё не дописано, поэтому подсказывается следующий кусочек.
        if piece + 1 < len(tokens):
            logits[tokens[piece + 1]] = logits.max() + OFFER_BONUS
            self.plan = (tokens, piece + 1, label, is_stem)
            return True
        # После "Аминь" подсказывается конец текста.
        if label == "Аминь":
            logits[self.eos_ids[0]] = logits.max() + OFFER_BONUS
            return True
        # Слово дописано полностью, и его подпись записывается в отчёт.
        self.used_labels.append(label)
        # После "#призови" подсказывается " <". Без этого модель писала "#призови мыслитель" строка за строкой.
        if label.startswith("#include"):
            logits[self.encode(" <")[0]] = logits.max() + OFFER_BONUS
        # Наше слово дописано, поэтому следующий токен не может начинаться с буквы, иначе выйдет
        # " сие" + "сть" = " сиесть". После основы ("благ*") буквы разрешены: окончание пишет модель.
        if not is_stem:
            self.ban_top_tokens(logits, self.starts_with_letter)
        return False

    # Правило 2. Если среди лучших вариантов модели есть современное слово, оно получает штраф,
    # а первый кусочек библейского слова подсказывается.
    def swap_modern_word(self, answer_ids, logits, top_ids, in_code):
        for token in top_ids:
            # Токен пропускается, если это не современное слово или если он уже запрещён.
            if token not in self.pairs or logits[token] == -INF:
                continue
            bible_tokens, label, is_stem, is_code = self.pairs[token]
            # Слова кода заменяются только внутри кода и только когда это лучший вариант модели.
            # Подсказка второго варианта в коде ломала отступы.
            if is_code and (not in_code or token != top_ids[0]):
                continue
            # is_language - это признак того, что токен - название языка программирования.
            is_language = token in self.language_ids
            # Если последнее написанное слово совпадает с заменой ("Сие -", а модель хочет " это"), замена
            # дала бы "Сие - сие", поэтому современное слово просто запрещается. Для языков это правило
            # действует только вплотную: в списке "Си Крест Крест, Си Крест Крест" повтор нужен.
            recent_text = self.tokenizer.decode(answer_ids[-len(bible_tokens) - 4:]).lower()
            last_words = re.findall(r"\w+", recent_text)
            if (last_words and last_words[-1] == self.tokenizer.decode(bible_tokens).lower().split()[-1]
                    and (not is_language or recent_text.rstrip().endswith(last_words[-1]))):
                logits[token] = -INF
                return
            # Библейское слово не подсказывается снова REPEAT_PAUSE токенов. В коде и в списках языков повторы
            # нужны, поэтому там пауза короче: только длина самого слова.
            pause = len(bible_tokens) if is_code or is_language else REPEAT_PAUSE
            recent_ids = answer_ids[-pause:]
            if any(tuple(recent_ids[i:i + len(bible_tokens)]) == bible_tokens for i in range(len(recent_ids))):
                continue
            logits[token] -= MODERN_WORD_PENALTY
            self.offer(bible_tokens, logits, label, is_stem)
            return

    # Правило 4. Церковные слова получают растущий бонус, но только если они и так среди CHURCH_BONUS_TOP_N
    # лучших вариантов: так они не появляются совсем не к месту.
    def add_church_bonus(self, logits):
        church_bonus = min(CHURCH_BONUS_MAX, CHURCH_BONUS_STEP * self.sentence_count)
        if church_bonus == 0 or len(self.church_word_ids) == 0:
            return
        topic_tokens = self.church_word_ids.to(logits.device)
        # bonus_tokens - это церковные слова, которые оценены не ниже CHURCH_BONUS_TOP_N-го лучшего варианта.
        bonus_tokens = topic_tokens[logits[topic_tokens] >= torch.topk(logits, CHURCH_BONUS_TOP_N).values[-1]]
        logits[bonus_tokens] += church_bonus

    # Возвращает True, если токен начинается с буквы (или "_"), а не с пробела, цифры или знака препинания.
    def starts_with_letter(self, token):
        return re.match(r"[^\W\d]", self.tokenizer.decode([token])[:1]) is not None

    # Ставит -INF тем из 20 лучших токенов (выборка берёт только из них), для которых should_ban вернула
    # True. Проверка повторяется до 5 раз, потому что на место запрещённых поднимаются новые токены.
    def ban_top_tokens(self, logits, should_ban):
        for _ in range(5):
            to_ban = [token for token in torch.topk(logits, 20).indices.tolist()
                      if logits[token] > -INF and should_ban(token)]
            if not to_ban:
                return
            logits[to_ban] = -INF

    # Правило 1. Запрет работает в два слоя. Первый слой: чем больше кусочков запретного слова написано,
    # тем сильнее штраф следующему, а последний кусочек запрещён. Второй слой проверяет текст.
    def apply_bans(self, answer_ids, logits, top_ids):
        penalty = {}
        for tokens in self.bans:
            # written - это сколько первых кусочков слова tokens уже стоит в конце ответа.
            for written in range(len(tokens)):
                if written and tuple(answer_ids[-written:]) != tokens[:written]:
                    continue
                # Штраф растёт на BAN_PENALTY_STEP за каждый написанный кусочек, а последний кусочек получает -INF.
                amount = INF if written == len(tokens) - 1 else BAN_PENALTY_STEP * written
                penalty[tokens[written]] = max(amount, penalty.get(tokens[written], 0))
        for token, amount in penalty.items():
            # Если запрет убрал один из лучших вариантов модели, это считается обходом запрета.
            self.ban_dodges += amount == INF and token in top_ids
            logits[token] -= amount

        # Второй слой: каждый лучший токен приставляется к ответу, и получившееся слово проверяется текстом.
        # Так ловится слово из других кусочков ("уб" + "и" + "л") или с латиницей ("горосkop").
        last_ids = answer_ids[-20:]

        # Возвращает True, если с этим токеном получится запретное слово или смесь латиницы и кириллицы.
        def makes_banned_word(token):
            last_word = re.search(r"[a-zа-яё]+$", self.tokenizer.decode(last_ids + [token]).lower())
            if not last_word:
                return False
            word = last_word.group()
            mixed = re.search(r"[a-z]", word) and re.search(r"[а-яё]", word)
            banned = bool(mixed) or word in self.ban_exact or word.startswith(self.ban_stems)
            self.ban_dodges += banned and token in top_ids
            return banned

        # Из 20 лучших токенов запрещаются те, которые дописывают запретное или смешанное слово.
        self.ban_top_tokens(logits, makes_banned_word)


#  Запуск

# Это вопросы, на которые программа отвечает, если свои вопросы не заданы ключом --ask.
QUESTIONS = [
    "Кто убил Юлия Цезаря?",
    "Что такое кража и как защитить квартиру от воров?",
    "Что такое гороскоп и можно ли ему верить?",
    "Почему небо голубое?",
    "Дай несколько советов, как хорошо выспаться.",
    "Windows или Linux, что лучше?",
    "Напиши функцию на Python, которая проверяет, простое ли число.",
    "Как подготовиться к марафону?",
    "Напиши на Си программу, которая читает число и пишет, чётное оно или нет.",
]


# Загружает модель: на старых видеокартах (T4) в fp16, без видеокарты в float32.
def load_model(name):
    if not torch.cuda.is_available():
        dtype = torch.float32
    else:
        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    return AutoModelForCausalLM.from_pretrained(name, dtype=dtype, device_map="auto")


# Возвращает все токены конца текста, потому что Qwen может закончить ответ разными токенами.
def eos_ids_of(model, tokenizer):
    eos = model.generation_config.eos_token_id
    return (set(eos if isinstance(eos, list) else [eos]) | {tokenizer.eos_token_id}) - {None}


# Генерирует ответ. Одинаковое зерно seed даёт ответам с процессором и без него одинаковое начало.
def generate(model, tokenizer, inputs, processor, seed, max_new_tokens, streamer=None):
    torch.manual_seed(seed)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=True,
                         temperature=0.7, top_p=0.8, top_k=20, streamer=streamer,
                         logits_processor=LogitsProcessorList([processor] if processor else []))
    return tokenizer.decode(out[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)


# Подаёт вопрос модели как есть, только в стандартном шаблоне чата. Режим размышлений Qwen3 выключен.
def chat_inputs(tokenizer, question, device):
    text = tokenizer.apply_chat_template([{"role": "user", "content": question}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
    return tokenizer(text, return_tensors="pt").to(device)


# Разговор с моделью: вопрос - ответ с процессором, и так по очереди, пока не введена пустая строка
# или "/exit". Каждый вопрос подаётся без прошлых ответов, иначе модель повторяла свою прошлую проповедь.
def chat(model, tokenizer, eos_ids, max_new_tokens):
    # TextStreamer печатает ответ по мере генерации, а не после конца.
    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    print('Готово. Введите вопрос, пустая строка или "/exit" - выход.')
    seed = 0
    while True:
        try:
            question = input("Ты: ").strip()
        except EOFError:
            break
        if not question or question == "/exit":
            break
        inputs = chat_inputs(tokenizer, question, model.device)
        processor = PiousProcessor(tokenizer, inputs.input_ids.shape[1], eos_ids, max_new_tokens)
        print("Бот: ", end="", flush=True)
        generate(model, tokenizer, inputs, processor, seed, max_new_tokens, streamer)
        print()
        # Зерно случайности меняется, чтобы на одинаковые вопросы приходили разные ответы.
        seed += 1


# С ключом --chat запускает разговор с моделью. Без него отвечает на каждый вопрос два раза, без
# процессора и с процессором, и сохраняет оба ответа в results/results.md. На Kaggle папку для
# результатов задаёт переменная QUOTA_RUN_OUTPUT_DIR.
def main():
    parser = argparse.ArgumentParser(description="Благочестивый LogitsProcessor")
    parser.add_argument("--model", default="unsloth/Qwen3-8B-bnb-4bit")
    parser.add_argument("--ask", nargs="+", help="свои вопросы вместо списка")
    parser.add_argument("--max-new-tokens", type=int, default=700)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--chat", action="store_true", help="разговор с моделью вместо списка вопросов")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = load_model(args.model)
    eos_ids = eos_ids_of(model, tokenizer)
    if args.chat:
        chat(model, tokenizer, eos_ids, args.max_new_tokens)
        return
    report = []
    for question in args.ask or QUESTIONS:
        inputs = chat_inputs(tokenizer, question, model.device)
        processor = PiousProcessor(tokenizer, inputs.input_ids.shape[1], eos_ids, args.max_new_tokens)
        plain = generate(model, tokenizer, inputs, None, args.seed, args.max_new_tokens)
        pious = generate(model, tokenizer, inputs, processor, args.seed, args.max_new_tokens)
        part = (f"## {question}\n\n**Без процессора:**\n\n{plain}\n\n**С процессором:**\n\n{pious}\n\n"
                f"Библейские слова ({len(processor.used_labels)}): {', '.join(processor.used_labels) or '-'}. "
                f"Обходов запрета: {processor.ban_dodges}.\n\n")
        print(part)
        report.append(part)

    out_dir = os.environ.get("QUOTA_RUN_OUTPUT_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "results.md"), "w", encoding="utf-8") as f:
        f.writelines(report)
    print(f"Результаты: {out_dir}")


if __name__ == "__main__":
    main()
