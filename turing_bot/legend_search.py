"""Find an answer from Timur's own legend by shared word stems.

The regex facts are exact but narrow: «В каком возрасте жениться?» misses a fact written for
«когда женишься». This index treats every legend reply (and the words of its pattern) as a
small document and picks the one sharing the rarest stems with the question. Only legend
texts are returned, so nothing foreign can leak in.
"""
import math
import re

STOP = set("""
тебя тебе твой твоя твое твои твоего твоей твоим тобой меня мене мной свой своя свои
какой какая какое какие каком какую сколько когда почему зачем где куда откуда кто что чего чем
есть было была были будет будешь буду быть есть если или вообще сейчас очень просто лучше
часто иногда всегда никогда много мало можно нужно надо тоже также ещё еще уже вот этот эта
это эти того тому этом этой знаешь думаешь хочешь можешь любишь нравится нравятся считаешь
слушай скажи расскажи интересно наверное правда реально вообще только даже ладно давай
которые который которая потому чтобы будто разве вроде кстати после перед через между
делаешь делал сделал сделать бывает было обычно самый самая самое лучший любимый любимая
одну один одна одно ночь ночью ночи утро утром времени время временем году годы года годом месяц месяца месяцев дней день дня часов часа часы минут неделю недели раза разу хотел хотела хотелось этого больше больший всех всего нибудь кому-нибудь кому жить живешь вечером вечер
""".split())


# Lines said to a particular listener only fit the question they were written for.
ADDRESSED = re.compile(r"(?:Мы с тобой|Можно,|Не знаю, как зовут|Давай|Договорились|Конечно, спрашивай|Ахах, спасибо|Спасибо|Пожалуйста)")


VERB = re.compile(r"(?:ешь|ишь|ешься|ишься|ете|ите|ает|ует|яет|ит|ют|ят|ал|ил|ел|ял|ала|ила|али|или|ться|тся|ть|ешь)$")


def _stems(text):
    words = re.findall(r"[а-яёa-z]{4,}", text.casefold().replace("ё", "е"))
    # Verbs («пользуешься», «выступал», «уходит») link unrelated facts; topics are nouns.
    return {w[:5] for w in words if w not in STOP and not VERB.search(w)}


class LegendSearch:
    def __init__(self, entries):
        """entries: iterable of (pattern_text, reply)."""
        self.docs = []
        df = {}
        for pattern, reply in entries:
            keys = _stems(re.sub(r"\\[a-zA-Z]|\(\?[:!=<]|[^\w\s-]", " ", pattern)) | _stems(reply)
            if not keys or "?" in reply:
                continue
            self.docs.append((reply, keys, _stems(pattern)))
            for k in keys:
                df[k] = df.get(k, 0) + 1
        n = max(1, len(self.docs))
        self.idf = {k: math.log(n / c) for k, c in df.items()}

    def find(self, question, skip=(), threshold=7.0):
        q = _stems(question)
        if not q:
            return None
        low = question.casefold().replace("ё", "е")
        if re.match(r"^(?:\w+,? )?(?:как (?:вам|тебе|дела|ты|настроение)|ну как)\b", low):
            return None
        need_number = bool(re.search(r"\bсколько\b", low))
        best, best_score = None, 0.0
        for reply, keys, pkeys in self.docs:
            if reply in skip or ADDRESSED.match(reply):
                continue
            if need_number and not re.search(r"\d", reply):
                continue
            shared = q & keys
            # Two shared stems, at least one of them from what the fact is about, or it is a coincidence.
            if len({k[:4] for k in shared}) < 2 or not (shared & pkeys):
                continue
            # A stem from the pattern (what the fact answers) counts more than one from the reply text.
            score = sum(self.idf.get(k, 0) * (1.5 if k in pkeys else 1.0) for k in shared)
            # Both links must come from what the fact answers; a word from its reply text is a coincidence.
            if len({k[:4] for k in shared & pkeys}) < 2:
                continue
            if score > best_score:
                best, best_score = reply, score
        return best if best_score >= threshold else None
