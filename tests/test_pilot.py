import json
import tempfile
import unittest
from pathlib import Path

from tiny_tongues.data import TARGET_IGNORE_ID, NextTokenDataset
from tiny_tongues.pilot import check_examples, prepare_splits
from tiny_tongues.tokenizer import CharacterTokenizer


class PilotTests(unittest.TestCase):
    def test_validation_splits_and_reply_only_targets(self) -> None:
        rows = [
            {"user": f"There are three {item}. One more arrives. How many are there now?",
             "assistant": "There are four."}
            for item in ("stones", "books", "cups", "buttons", "birds", "blocks")
        ]
        rows += [rows[0], {**rows[0], "assistant": "Three plus one is four.",
                          "user": "There are three shells. One more arrives. How many now?"}]
        accepted, rejected = check_examples(rows)
        self.assertEqual(len(accepted), 6)
        self.assertEqual(len(rejected), 2)
        with tempfile.TemporaryDirectory() as directory:
            corpus = Path(directory) / "corpus"
            splits, _ = prepare_splits(accepted, corpus)
            self.assertEqual(len(splits["train"]), 4)
            self.assertEqual(len(splits["validation"]), 2)
            self.assertTrue(splits["test"])
            self.assertTrue(all(row["count"] == 4 for row in splits["test"]))
            path = corpus / "train.jsonl"
            row = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
            tokenizer = CharacterTokenizer.train([row["text"]])
            _, targets = NextTokenDataset.from_jsonl(path, tokenizer)[0]
            boundary = row["reply_start"]
            self.assertTrue((targets[:boundary] == TARGET_IGNORE_ID).all())
            self.assertEqual(targets[boundary].item(), tokenizer.encode("T", boundaries=False)[0])
            self.assertEqual(targets[-1].item(), tokenizer.token_to_id["<eos>"])
