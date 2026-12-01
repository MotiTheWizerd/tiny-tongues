import json
import tempfile
import unittest
from pathlib import Path

import torch

from tiny_tongues.data import (
    TARGET_IGNORE_ID,
    NextTokenCollator,
    NextTokenDataset,
    make_data_loader,
)
from tiny_tongues.tokenizer import CharacterTokenizer


class NextTokenDatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tokenizer = CharacterTokenizer.train(["nari.", "vako ki."])

    def test_input_and_target_are_shifted_by_one_token(self) -> None:
        dataset = NextTokenDataset(["nari."], self.tokenizer)
        inputs, targets = dataset[0]
        complete = self.tokenizer.encode("nari.")
        self.assertEqual(inputs.tolist(), complete[:-1])
        self.assertEqual(targets.tolist(), complete[1:])

    def test_boundaries_are_preserved_on_correct_sides(self) -> None:
        inputs, targets = NextTokenDataset(["nari."], self.tokenizer)[0]
        lookup = self.tokenizer.token_to_id
        self.assertEqual(inputs[0].item(), lookup["<bos>"])
        self.assertEqual(targets[-1].item(), lookup["<eos>"])

    def test_jsonl_loader_reads_text_field(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            rows = [{"text": "nari."}, {"text": "vako ki."}]
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            dataset = NextTokenDataset.from_jsonl(path, self.tokenizer)
        self.assertEqual(len(dataset), 2)


class NextTokenCollatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tokenizer = CharacterTokenizer.train(["nari.", "vako ki."])
        self.dataset = NextTokenDataset(["nari.", "vako ki."], self.tokenizer)
        self.batch = NextTokenCollator(self.tokenizer.pad_id)(
            [self.dataset[0], self.dataset[1]]
        )

    def test_batch_shapes_match_longest_example(self) -> None:
        longest_length = len(self.tokenizer.encode("vako ki.")) - 1
        self.assertEqual(self.batch.input_ids.shape, (2, longest_length))
        self.assertEqual(self.batch.target_ids.shape, (2, longest_length))

    def test_short_input_is_padded_with_pad_id(self) -> None:
        short_length = len(self.tokenizer.encode("nari.")) - 1
        padding = self.batch.input_ids[0, short_length:]
        self.assertTrue(torch.equal(padding, torch.zeros_like(padding)))

    def test_short_target_is_padded_with_ignore_id(self) -> None:
        short_length = len(self.tokenizer.encode("nari.")) - 1
        padding = self.batch.target_ids[0, short_length:]
        self.assertTrue(
            torch.equal(padding, torch.full_like(padding, TARGET_IGNORE_ID))
        )

    def test_empty_batch_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty batch"):
            NextTokenCollator(self.tokenizer.pad_id)([])

    def test_seeded_shuffling_is_reproducible(self) -> None:
        loaders = [
            make_data_loader(
                self.dataset,
                batch_size=1,
                pad_id=self.tokenizer.pad_id,
                shuffle=True,
                seed=19,
            )
            for _ in range(2)
        ]
        orders = [
            [batch.input_ids.tolist() for batch in loader]
            for loader in loaders
        ]
        self.assertEqual(orders[0], orders[1])


if __name__ == "__main__":
    unittest.main()
