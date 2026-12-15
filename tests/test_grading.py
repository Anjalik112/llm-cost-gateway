import json
from pathlib import Path

import pytest

from evals.grading import is_correct

DATASET = json.loads((Path(__file__).parents[1] / "evals" / "dataset.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("answer, item, expected", [
    ("Ears", {"answer_type": "choice", "answer": "ears", "choices": ["eyes", "ears", "nose"]}, True),
    ("ears or eyes", {"answer_type": "choice", "answer": "ears", "choices": ["eyes", "ears", "nose"]}, False),
    ("four", {"answer_type": "choice", "answer": "four", "choices": ["two", "four", "fourteen"]}, True),
    ("$1,250.00", {"answer_type": "number", "answer": "1250"}, True),
    ("The answer is 21 dollars.", {"answer_type": "number", "answer": "21"}, True),
    ("18", {"answer_type": "number", "answer": "21"}, False),
    ("B", {"answer_type": "letter", "answer": "B"}, True),
    ("(B) Dan finished second.", {"answer_type": "letter", "answer": "B"}, True),
    ("A", {"answer_type": "letter", "answer": "B"}, False),
    ("['a', 'b']", {"answer_type": "python", "answer": "['a', 'b']"}, True),
    ('```python\n["a","b"]\n```', {"answer_type": "python", "answer": "['a', 'b']"}, True),
    ("hello", {"answer_type": "python", "answer": "'hello'"}, False),
    ("(1, 2)", {"answer_type": "python", "answer": "[1, 2]"}, False),
    ("", {"answer_type": "number", "answer": "0"}, False),
])
def test_grading_rules(answer, item, expected):
    assert is_correct(answer, item) is expected


def test_every_expected_answer_grades_as_correct():
    assert [it["id"] for it in DATASET if not is_correct(it["answer"], it)] == []


def test_dataset_shape():
    tiers = [it["tier"] for it in DATASET]
    assert len(DATASET) >= 100
    assert {t: tiers.count(t) for t in set(tiers)} == {"simple": 30, "medium": 40, "hard": 50}
    assert len({it["id"] for it in DATASET}) == len(DATASET)
