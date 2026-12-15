"""Grades a model's answer against the expected answer, one rule per answer type.

choice : the correct option appears as a word and no other option does
number : the last number in the answer equals the expected number
letter : the option letter, e.g. "B", "(B)" or "B) Dan finished second."
python : the Python value, compared as a value when both sides parse (so 'a' == "a")
"""

from __future__ import annotations

import ast
import re

NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def _word_in(word: str, text: str) -> bool:
    return re.search(rf"(?<![\w-]){re.escape(word.lower())}(?![\w-])", text) is not None


def grade_choice(answer: str, expected: str, choices: list[str]) -> bool:
    text = answer.lower()
    if not _word_in(expected, text):
        return False
    others = [c for c in choices if c.lower() != expected.lower() and c.lower() not in expected.lower()]
    return not any(_word_in(c, text) for c in others)


def grade_number(answer: str, expected: str) -> bool:
    text = answer.replace(",", "").replace("$", "")
    numbers = NUMBER.findall(text)
    if not numbers:
        return False
    try:
        return abs(float(numbers[-1]) - float(expected)) < 1e-6
    except ValueError:
        return False


def grade_letter(answer: str, expected: str) -> bool:
    text = answer.strip()
    match = re.search(r"\(([A-G])\)", text)
    if match is None:
        match = re.match(r"^(?:answer\s*[:\-]?\s*)?([A-G])(?:[).:\s]|$)", text, flags=re.IGNORECASE)
    return match is not None and match.group(1).upper() == expected.upper()


def _strip_code(text: str) -> str:
    text = text.strip()
    fence = re.search(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    text = text.strip("`").strip()
    # "f(...) returns X" or "Output: X" -> X
    text = re.sub(r"^(?:output|answer|result|returns?)\s*[:=]?\s*", "", text, flags=re.IGNORECASE)
    lines = [line for line in text.splitlines() if line.strip()]
    return lines[-1].strip() if lines else ""


def grade_python(answer: str, expected: str) -> bool:
    got = _strip_code(answer)
    try:
        return ast.literal_eval(got) == ast.literal_eval(expected)
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return " ".join(got.split()) == " ".join(expected.split())


def is_correct(answer: str, item: dict) -> bool:
    if not answer:
        return False
    kind = item.get("answer_type", "contains")
    if kind == "choice":
        return grade_choice(answer, item["answer"], item["choices"])
    if kind == "number":
        return grade_number(answer, item["answer"])
    if kind == "letter":
        return grade_letter(answer, item["answer"])
    if kind == "python":
        return grade_python(answer, item["answer"])
    # the original 20-question set: every listed term must appear as a word
    terms = item.get("must_contain", [item.get("answer", "")])
    return all(_word_in(t, answer.lower()) for t in terms)
