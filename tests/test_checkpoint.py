import tempfile
import unittest
from pathlib import Path

import torch

from tiny_tongues.checkpoint import load_checkpoint, save_checkpoint
from tiny_tongues.model import TinyLanguageModel
from tiny_tongues.tokenizer import CharacterTokenizer


class CheckpointTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        self.tokenizer = CharacterTokenizer.train(["nari."])
        self.model = TinyLanguageModel(
            vocabulary_size=len(self.tokenizer.tokens),
            embedding_size=16,
            maximum_sequence_length=64,
            number_of_blocks=2,
        )
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.003)
        inputs = torch.tensor([[1, 4, 5]])
        self.model(inputs).sum().backward()
        self.optimizer.step()
        self.inputs = inputs

    def test_round_trip_preserves_predictions_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "checkpoint.pt"
            save_checkpoint(
                path,
                model=self.model,
                tokenizer=self.tokenizer,
                optimizer=self.optimizer,
                epoch=5,
                step=105,
                seed=7,
                metrics={"validation_loss": 0.3451},
            )
            loaded = load_checkpoint(path, device="cpu")

        self.assertTrue(
            torch.equal(self.model(self.inputs), loaded.model(self.inputs))
        )
        self.assertEqual(loaded.model.config, self.model.config)
        self.assertEqual(loaded.tokenizer, self.tokenizer)
        self.assertEqual((loaded.epoch, loaded.step, loaded.seed), (5, 105, 7))
        self.assertEqual(loaded.metrics["validation_loss"], 0.3451)
        self.assertIsNotNone(loaded.optimizer_state)

    def test_checkpoint_contains_only_cpu_state_tensors(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            save_checkpoint(
                path,
                model=self.model,
                tokenizer=self.tokenizer,
                optimizer=self.optimizer,
                epoch=1,
                step=1,
                seed=7,
                metrics={},
            )
            payload = torch.load(path, weights_only=True)
        self.assertTrue(
            all(tensor.device.type == "cpu" for tensor in payload["model_state"].values())
        )

    def test_unknown_format_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            torch.save({"format_version": 999}, path)
            with self.assertRaisesRegex(ValueError, "unsupported checkpoint"):
                load_checkpoint(path)

    def test_checkpoint_without_head_count_loads_as_the_original_single_head(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            save_checkpoint(
                path,
                model=self.model,
                tokenizer=self.tokenizer,
                optimizer=self.optimizer,
                epoch=5,
                step=105,
                seed=7,
                metrics={},
            )
            payload = torch.load(path, weights_only=True)
            del payload["model_config"]["number_of_heads"]
            torch.save(payload, path)

            loaded = load_checkpoint(path)

        self.assertEqual(loaded.model.config.number_of_heads, 1)
        self.assertTrue(torch.equal(self.model(self.inputs), loaded.model(self.inputs)))


if __name__ == "__main__":
    unittest.main()
