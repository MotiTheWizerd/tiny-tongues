"""Definition of the deterministic baseline language, Luma.

Luma uses explicit role particles, so word roles remain learnable even when
word order changes later. A sentence means: SUBJECT does VERB to OBJECT.
"""

from dataclasses import asdict, dataclass
from itertools import product


NOUNS = ("nari", "vako", "sela", "tumi", "pelo", "ravi")
VERBS = ("mira", "danu", "kefi", "loma")
TENSES = {"past": "pa", "present": "na", "future": "fu"}


@dataclass(frozen=True)
class Example:
    subject: str
    verb: str
    object: str
    tense: str

    @property
    def text(self) -> str:
        """Render as: subject-agent tense object-patient verb."""
        return (
            f"{self.subject} ki {TENSES[self.tense]} "
            f"{self.object} lo {self.verb}."
        )

    def record(self) -> dict[str, str]:
        return {"text": self.text, **asdict(self)}


def all_examples() -> list[Example]:
    """Return every valid meaning in a stable order."""
    return [
        Example(subject, verb, object_, tense)
        for subject, verb, object_, tense in product(
            NOUNS, VERBS, NOUNS, TENSES
        )
        if subject != object_
    ]


def split_examples() -> dict[str, list[Example]]:
    """Create deterministic compositional splits.

    Test examples hold out a directed noun pair. Validation holds out a
    different pair. Every noun, verb, tense, and individual role still appears
    in training.
    """
    test_pairs = {("nari", "tumi"), ("sela", "ravi")}
    validation_pairs = {("vako", "pelo")}
    splits: dict[str, list[Example]] = {"train": [], "validation": [], "test": []}

    for example in all_examples():
        pair = (example.subject, example.object)
        if pair in test_pairs:
            splits["test"].append(example)
        elif pair in validation_pairs:
            splits["validation"].append(example)
        else:
            splits["train"].append(example)

    return splits

