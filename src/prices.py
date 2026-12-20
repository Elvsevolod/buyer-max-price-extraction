"""Find possible price mentions. Keep offsets into the original buyer message."""

import re
from typing import NamedTuple

SMALL = r"од(?:ин|на|ну)|дв[ае]|три|четыре|пять|шесть|семь|восемь|девять"
TEENS = r"десять|одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|семнадцать|восемнадцать|девятнадцать"
TENS = r"двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто"
HUNDREDS = r"сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот"
WORD = rf"(?:{HUNDREDS}|{TENS}|{TEENS}|{SMALL}|полторы|полтора|сотен|сотни|сотку|тысячу|тысяча|миллион)"
DIGIT = r"\d+(?:(?:[ \u00a0\u202f]+(?=\d{3}(?!\d))|[.,])\d+)*"
UNIT = r"(?:тыс(?:яч[иуа]?)?|т[.]?р|тк|кк|[ткkт]|млн|миллион(?:а|ов)?|лям(?:а|ов)?|лимон(?:а|ов)?|млрд|сотк[иа])"
RUB = r"(?:руб(?:л(?:я|ей|ь))?|р|₽|рубл[яь]|рублей|\$|€)"
PRICE = re.compile(
    rf"(?:{DIGIT}|(?<!\w){WORD}(?: +{WORD})*(?!\w))(?: *(?:{UNIT})(?![а-яa-z]))?(?: *{RUB}(?![а-яa-z]))?",
    re.IGNORECASE,
)


class Span(NamedTuple):
    message: int
    start: int
    end: int
    text: str


def spans(row):
    return [
        Span(i, m.start(), m.end(), m.group())
        for i, msg in enumerate(row["messages"])
        if not msg["side"]
        for m in PRICE.finditer(msg["text"])
    ]


def context(row, span):
    msgs = row["messages"]
    text = msgs[span.message]["text"]
    return text[: span.start].lower(), text[span.end :].lower()


def extended(row):
    """Keep initial boundaries and add alternatives for uncommon spellings."""
    extra = []
    for s in spans(row):
        msg = row["messages"][s.message]["text"]
        tail = msg[s.end :]
        ends = {s.end}
        if s.text[-1].isdigit():
            suffix = re.match(
                r"[ \u00a0\u202f]*(?:₽|т\.\s*р\.?|мил|мл|м|тыщ)(?![а-я])",
                tail,
                re.IGNORECASE,
            )
            if suffix:
                ends.add(s.end + suffix.end())
        if re.search(r"т\.р$", s.text.lower()) and tail.startswith("."):
            ends.add(s.end + 1)
        for end in sorted(ends):
            extra.append(Span(s.message, s.start, end, msg[s.start : end]))
    return extra
