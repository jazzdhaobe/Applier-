"""Deterministic answers for Naukri's screening-question chatbot.

Answers come from jab/data/user_data.json. Each question is matched against
keyword rules (most specific first); options (chips / radios / checkboxes)
are then picked by closest text match to that answer.
"""
from __future__ import annotations

import difflib
import json
import re
from pathlib import Path

DEFAULT_USER_DATA = Path(__file__).resolve().parents[1] / "data" / "user_data.json"


def load_user_data(path: str | Path = DEFAULT_USER_DATA) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _first_number(text: str) -> str:
    match = re.search(r"\d+(?:\.\d+)?", text or "")
    return match.group(0) if match else ""


class ScreeningAnswerer:
    def __init__(self, user_data: dict, experience_years: str | int = "3"):
        self.data = user_data or {}
        self.experience_years = str(experience_years)
        get = lambda key, default="": str(self.data.get(key, default) or default)  # noqa: E731
        # (pattern, answer) — order matters: most specific first.
        self.rules = [
            (r"notice|join(ing)?\b|how soon|start date|serving", get("Notice period", "30 Days")),
            (r"expected (ctc|salary|compensation)|expectation|desired (ctc|salary)", get("Expected salary")),
            (r"current (ctc|salary|compensation)|\bctc\b|salary|compensation|package", get("Salary")),
            (r"relocat|willing to (move|work)|open to (move|work)|comfortable (to|with) (work|relocat)", "Yes"),
            (r"preferred (work )?location|prefer(red)? to work", get("Preferred work location")),
            (r"current (location|city)|where (do|are) you (live|located|based)|located in|resid", get("Location")),
            (r"date of birth|\bdob\b|birth", get("Date of birth")),
            (r"gender", get("Gender")),
            (r"first name", get("First name")),
            (r"last name|surname", get("Last name")),
            (r"full name|your name", get("Full name")),
            (r"e-?mail", get("Email")),
            (r"mobile|phone|contact number", get("Mobile")),
            # Yes/no phrasing ("Do you have experience in X?") is a yes, not a number.
            (r"^\s*(do|does|have|has|are|is|can|will|would|did)\b(?!.*\bhow (many|much|long)\b)", "Yes"),
            (r"experience|years|yrs", self.experience_years),
            (r"worked (at|for|with) (our|this)|previously employed|ex-?employee", "No"),
        ]

    NUMERIC_TOPICS = re.compile(r"notice|join|ctc|salary|compensation|package|experience|years|yrs")
    UNIT_HINT = re.compile(r"lakh|lpa|lacs|\bin (days|months|years)\b|numeric|number of|how many|how much")

    def answer(self, question: str) -> str:
        q = (question or "").lower()
        for pattern, value in self.rules:
            if value and re.search(pattern, q):
                return value
        return "Yes"

    def answer_text(self, question: str) -> str:
        """Answer for a free-text box: bare number when a numeric unit is asked for."""
        q = (question or "").lower()
        value = self.answer(q)
        if self.NUMERIC_TOPICS.search(q) and self.UNIT_HINT.search(q) and _first_number(value):
            return _first_number(value)
        return value

    @staticmethod
    def choose_option(answer: str, options: list[str]) -> int:
        """Index of the option that best matches the answer (0 when nothing is close)."""
        if not options:
            return -1
        normalized = [re.sub(r"\s+", " ", o or "").strip().lower() for o in options]
        target = (answer or "").strip().lower()
        for i, option in enumerate(normalized):
            if option == target:
                return i
        number = _first_number(target)
        if number:
            for i, option in enumerate(normalized):
                if re.search(rf"(?<![\d.]){re.escape(number)}(?![\d.])", option):
                    return i
        for i, option in enumerate(normalized):
            if target and (target in option or (option and option in target)):
                return i
        scores = [difflib.SequenceMatcher(None, target, o).ratio() for o in normalized]
        best = max(range(len(options)), key=scores.__getitem__)
        return best if scores[best] >= 0.4 else 0
