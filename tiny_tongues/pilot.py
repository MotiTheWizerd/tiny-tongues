"""Prepare and run a controlled one-arrival versus group-arrival experiment."""

import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path

from tiny_tongues.experiments import write_json_atomic


NUMBERS = "zero one two three four five six seven eight nine ten eleven twelve".split()
COUNT_WORDS = NUMBERS + "thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
NUMBER = re.compile(r"\b(?:" + "|".join(COUNT_WORDS) + r"|\d+)\b", re.IGNORECASE)
ARITHMETIC = re.compile(r"[+=×÷]|\b(?:plus|adding|addition|sum|equals?)\b", re.IGNORECASE)
ORDINALS = "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth".split()
ORDINAL = re.compile(r"\b(?:" + "|".join(ORDINALS) + r")\b", re.IGNORECASE)
ONE_MORE = re.compile(r"\b(?:one|1)\s+(?:more|additional)\b", re.IGNORECASE)
ARRIVAL = re.compile(
    r"\b(?:arriv\w*|join\w*|adds?|added|gets?|brings?|brought|puts?|places?|placed|"
    r"lands?|enters?|(?:walks?|comes?|flies|swims?|drives?|pulls?|drops?|falls?) in)\b", re.IGNORECASE,
)


def counts(text: str) -> list[int]:
    return [int(word) if word.isdecimal() else COUNT_WORDS.index(word)
            for word in NUMBER.findall(text.casefold())]


def question_key(question: str) -> str:
    return " ".join(question.casefold().split())


def check_examples(examples: list[dict]) -> tuple[list[dict], list[dict]]:
    accepted, rejected = [], []
    seen: set[str] = set()
    for index, row in enumerate(examples, 1):
        question, answer = row["user"].strip(), row["assistant"].strip()
        key = question_key(question)
        quantities = counts(question)
        if re.search(r"\bempty\b", question, re.IGNORECASE):
            quantities.insert(0, 0)
        start = quantities[0] if quantities else -1
        ordinal = ORDINAL.search(question)
        tail = quantities[1:]
        if key in seen:
            reason = "Repeated question"
        elif start < 0:
            reason = "Could not find a starting count"
        elif start > 11:
            reason = "Starting count is outside the pilot range of zero to eleven"
        elif tail not in ([], [1]):
            reason = "The question has an unexpected quantity after the starting count"
        elif ordinal and ORDINALS.index(ordinal.group().casefold()) + 1 != start + 1:
            reason = "The incoming ordinal does not follow the starting count"
        elif not (ONE_MORE.search(question) or ARRIVAL.search(question)):
            reason = "Could not recognize a one-object arrival"
        elif not tail and not ordinal and not re.search(r"\b(?:another|an?)\s+\w+", question, re.IGNORECASE):
            reason = "Could not identify a single incoming object"
        elif ARITHMETIC.search(question):
            reason = "Question uses explicit arithmetic wording or symbols"
        elif ARITHMETIC.search(answer) or re.search(r"\b(?:add|added|adds)\b", answer, re.IGNORECASE):
            reason = "Reply explains the arithmetic instead of just stating the resulting count"
        elif counts(answer) != [start + 1]:
            reason = f"Reply should state {NUMBERS[start + 1]} as its only quantity"
        else:
            seen.add(key)
            accepted.append({"user": question, "assistant": answer, "count": start + 1,
                             **({"teacher": row["teacher"]} if row.get("teacher") else {})})
            continue
        rejected.append({"row": index, "reason": reason, "user": question, "assistant": answer})
    return accepted, rejected


def group_tests() -> list[dict]:
    scenes = (("stone", "tray"), ("button", "tin"), ("shell", "basket"))
    rows = []
    for incoming in (2, 3, 4):
        for start in range(1, 13 - incoming):
            item, container = scenes[(start + incoming) % len(scenes)]
            initial = item if start == 1 else f"{item}s"
            rows.append({
                "user": f"The {container} has {NUMBERS[start]} {initial}. Someone puts {NUMBERS[incoming]} more {item}s there. How many are there now?",
                "assistant": f"There are {NUMBERS[start + incoming]} {item}s.",
                "count": start + incoming,
            })
    return rows


def prompt_for(question: str) -> str:
    return f"User: {question}\nAssistant: "


def prepare_splits(examples: list[dict], corpus: Path, *, number_only: bool = False) -> tuple[dict[str, list[dict]], int]:
    shuffled = list(examples)
    random.Random(7).shuffle(shuffled)
    validation_size = max(2, math.ceil(len(shuffled) * 0.15))
    remaining = Counter(row["count"] for row in shuffled)
    training = []
    validation = []
    for row in shuffled:
        count = row["count"]
        if len(validation) < validation_size and remaining[count] > 1:
            validation.append(row)
            remaining[count] -= 1
        else:
            training.append(row)
    if len(validation) < 2:
        raise ValueError("Need at least two extra examples for validation while retaining every count in training.")
    tests = [row for row in group_tests() if row["count"] in remaining]
    if not tests:
        raise ValueError("Need at least one resulting count from three to twelve for group-arrival testing.")
    splits = {"train": training, "validation": validation, "test": tests}
    corpus.mkdir()
    longest = 0
    for split, rows in splits.items():
        with (corpus / f"{split}.jsonl").open("w", encoding="utf-8") as output:
            for row in rows:
                prefix = prompt_for(row["user"])
                longest = max(longest, len(prefix + row["assistant"]) + 1, len(prefix) + 49)
                answer = NUMBERS[row["count"]] if number_only else row["assistant"]
                print(json.dumps({**row, "assistant": answer, "text": prefix + answer,
                                  "reply_start": len(prefix)}, ensure_ascii=False), file=output)
    write_json_atomic(corpus / "manifest.json", {
        "language": "en", "format": "assistant-reply", "answer_format": "number-word" if number_only else "sentence",
        "counts": {key: len(rows) for key, rows in splits.items()},
    })
    return splits, longest


def run(job: Path) -> None:
    import torch

    from tiny_tongues import train_baseline
    from tiny_tongues.checkpoint import load_checkpoint
    from tiny_tongues.generation import greedy_generate
    from tiny_tongues.tokenizer import CharacterTokenizer

    request = json.loads((job / "request.json").read_text(encoding="utf-8"))
    state = {"run_id": job.parent.name, "status": "preparing", "rejected": request["rejected"]}
    status_path = job / "status.json"
    try:
        number_only = request.get("number_only", False)
        corpus = job / "corpus"
        splits, context = prepare_splits(request["examples"], corpus, number_only=number_only)
        tokenizer_path = job / "tokenizer.json"
        # Retain the original training vocabulary for paired comparisons.
        CharacterTokenizer.train(
            prompt_for(row["user"]) + row["assistant"] for row in splits["train"]
        ).save(tokenizer_path)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        state.update(status="training", answer_format="number-word" if number_only else "sentence",
                     counts={key: len(rows) for key, rows in splits.items()})
        write_json_atomic(status_path, state)
        train_baseline.main([
            "--corpus", str(corpus), "--tokenizer", str(tokenizer_path),
            "--runs-root", str(job.parent.parent), "--run-id", job.parent.name,
            "--run-name", request["name"], "--epochs", str(request["epochs"]),
            "--maximum-sequence-length", str(context), "--device", device,
            "--embedding-size", "48", "--number-of-heads", "4",
        ])
        state.update(status="scoring")
        write_json_atomic(status_path, state)
        checkpoint = load_checkpoint(job.parent / "checkpoint.pt", device=device)
        scores = {}
        for split in ("validation", "test"):
            cases = []
            for row in splits[split]:
                result = greedy_generate(checkpoint.model, checkpoint.tokenizer,
                    prompt=prompt_for(row["user"]), device=device, maximum_new_tokens=48)
                reply = checkpoint.tokenizer.decode(result.generated_token_ids).strip()
                correct = (
                    reply.casefold() == NUMBERS[row["count"]] and result.stop_reason == "eos"
                    if number_only else counts(reply) == [row["count"]]
                )
                cases.append({"user": row["user"], "reply": reply, "expected": row["count"],
                              "correct": correct})
            scores[split] = {"correct": sum(case["correct"] for case in cases), "total": len(cases), "cases": cases}
        state.update(status="completed", scores=scores)
    except Exception as error:
        state.update(status="failed", error=str(error))
    write_json_atomic(status_path, state)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
