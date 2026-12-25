"""Prepares text for the model and tidies what comes back."""
import re
from collections import Counter

TURN = re.compile(r"^\s*([A-Z][\w .'-]{0,24}):\s+(.+)$")


EVERYDAY = set("""a about after all also am an and are as ask at be because before bring but by bye call can come could did do does don't for from get give go going good great
had has have he hello here hey hi his how i if in is it it's just keep let let's look make maybe me meet my need next nice no not now of oh ok okay on one or our perfect please put
right see send she should so some sorry sure take tell thank thanks that that's the their them then there these they this time to today tomorrow too try urgent wait was we well were
what what's when where which who why will with would yeah yep yes yesterday you your doctors people phones researchers""".split())


def clean(text: str) -> str:
    """The same cleaning that was used in training, so the model sees text it knows."""
    text = re.sub(r"<[^>\n]*>", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def units(text: str) -> list[str]:
    """Chat lines, or sentences when it is ordinary text. Long text is only ever cut between these."""
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    if sum(bool(TURN.match(x)) for x in lines) >= max(2, len(lines) * 0.5):
        return lines
    return [s for x in lines for s in re.split(r"(?<=[.!?])\s+", x) if s]


def split(text: str, size, limit: int) -> list[str]:
    """Groups lines into parts of at most `limit` tokens. `size` counts the tokens of a string."""
    parts, now, used = [], [], 0
    for u in units(text):
        n = size(clean(u))
        while n > limit:  # one endless sentence
            words = u.split()
            cut = max(1, int(len(words) * limit / n * 0.9))
            if now:
                parts.append(" ".join(now))
                now, used = [], 0
            parts.append(" ".join(words[:cut]))
            u = " ".join(words[cut:])
            n = size(clean(u))
        if now and used + n > limit:
            parts.append(" ".join(now))
            now, used = [], 0
        if u:
            now.append(u)
            used += n
    if now:
        parts.append(" ".join(now))
    if len(parts) > 1 and size(clean(parts[-1])) < limit * 0.15 and size(clean(f"{parts[-2]} {parts[-1]}")) <= limit * 1.2:
        parts[-2:] = [f"{parts[-2]} {parts[-1]}"]
    return parts


def recase(summary: str, source: str) -> str:
    """The model writes only small letters. Names and places get their capitals back from the source text."""
    seen: dict[str, Counter] = {}
    for m in re.finditer(r"[^\W\d_][\w'’]*", source):
        word = m.group()
        before = source[: m.start()].rsplit("\n", 1)[-1].rstrip(' "“(')
        # The first word of a sentence always has a capital, so for everyday words that proves nothing.
        if (not before or before[-1] in ".!?:") and word.lower() in EVERYDAY and source[m.end() : m.end() + 1] != ":":
            word = word.lower()
        seen.setdefault(word.lower(), Counter())[word] += 1

    def fix(m: re.Match) -> str:
        w = m.group()
        base = re.sub(r"['’]s$", "", w)
        forms = seen.get(w) or seen.get(base)
        if w == "i" or re.match(r"i['’]", w):
            return "I" + w[1:]
        if not forms:
            return w
        best = forms.most_common(1)[0][0]
        small = sum(v for k, v in forms.items() if k.islower())
        if best.islower() or small >= forms[best] or (len(best) > 3 and best.isupper() and source.isupper()):
            return w
        return best + w[len(base):] if w not in seen else best

    text = re.sub(r"[^\W\d_][\w'’]*", fix, summary)
    text = re.sub(r"\s+([.,!?;:])", r"\1", text).strip()
    text = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)
    return text if not text or text[-1] in ".!?" else text + "."
