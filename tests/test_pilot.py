import json
import tempfile
import unittest
from pathlib import Path

from tiny_tongues.data import TARGET_IGNORE_ID, NextTokenDataset
from tiny_tongues.pilot import check_examples, prepare_splits
from tiny_tongues.tokenizer import CharacterTokenizer


class PilotTests(unittest.TestCase):
    def test_recognizes_natural_arrivals_and_reports_the_field_that_failed(self) -> None:
        rows = [
            {"user": "A bag holds 11 marbles. One more marble is dropped in. How many now?", "assistant": "Twelve."},
            {"user": "Two cars are in a lot. A third car pulls in. How many now?", "assistant": "Three."},
            {"user": "Four keys are on a ring. One more key is clipped on. How many now?", "assistant": "Five."},
            {"user": "Thirteen shells are in a bucket. One more shell is added. How many now?", "assistant": "Fourteen."},
            {"user": "Three pears are in a bowl. One more pear arrives. How many now?", "assistant": "Three plus one is four."},
            {"user": "Two dogs are in a yard. A fourth dog comes in. How many now?", "assistant": "Three."},
        ]
        accepted, rejected = check_examples(rows)
        self.assertEqual([row["count"] for row in accepted], [12, 3, 5])
        self.assertIn("outside the pilot range", rejected[0]["reason"])
        self.assertIn("Reply explains", rejected[1]["reason"])
        self.assertEqual(rejected[1]["assistant"], rows[4]["assistant"])
        self.assertIn("ordinal", rejected[2]["reason"])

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
            splits, context = prepare_splits(accepted, corpus)
            number_corpus = Path(directory) / "number-corpus"
            number_splits, number_context = prepare_splits(accepted, number_corpus, number_only=True)
            self.assertEqual(number_splits, splits)
            self.assertEqual(number_context, context)
            number_row = json.loads((number_corpus / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(number_row["text"][number_row["reply_start"]:], "four")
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
