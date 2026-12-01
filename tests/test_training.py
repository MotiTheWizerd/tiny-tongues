import math
import json
import tempfile
import unittest
from pathlib import Path

import torch

from tiny_tongues.data import TARGET_IGNORE_ID, NextTokenBatch
from tiny_tongues.model import TinyLanguageModel
from tiny_tongues.training import (
    EpochMetrics,
    append_metrics,
    evaluate_loss,
    next_token_loss,
    set_random_seed,
    train_epochs,
    train_steps,
)


class NextTokenLossTests(unittest.TestCase):
    def test_uniform_logits_have_log_vocabulary_loss(self) -> None:
        logits = torch.zeros(2, 3, 22)
        targets = torch.tensor([[1, 2, 3], [4, 5, 6]])
        loss = next_token_loss(logits, targets)
        self.assertAlmostEqual(loss.item(), math.log(22), places=6)

    def test_ignored_positions_do_not_change_loss(self) -> None:
        torch.manual_seed(7)
        logits = torch.randn(1, 3, 22)
        targets = torch.tensor([[5, 6, TARGET_IGNORE_ID]])
        changed_ignored_logits = logits.clone()
        changed_ignored_logits[:, 2] = torch.randn(22) * 1000

        original_loss = next_token_loss(logits, targets)
        changed_loss = next_token_loss(changed_ignored_logits, targets)

        self.assertTrue(torch.equal(original_loss, changed_loss))

    def test_loss_reaches_every_model_parameter(self) -> None:
        model = TinyLanguageModel(22, 16, 64, number_of_blocks=2)
        input_ids = torch.tensor([[1, 4, 5], [1, 6, 0]])
        target_ids = torch.tensor([[4, 5, 2], [6, 2, TARGET_IGNORE_ID]])
        loss = next_token_loss(model(input_ids), target_ids)
        loss.backward()
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)

    def test_mismatched_shapes_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "dimensions must match"):
            next_token_loss(torch.randn(2, 3, 22), torch.ones(2, 4, dtype=torch.long))

    def test_fully_ignored_batch_is_rejected(self) -> None:
        targets = torch.full((2, 3), TARGET_IGNORE_ID)
        with self.assertRaisesRegex(ValueError, "at least one target"):
            next_token_loss(torch.randn(2, 3, 22), targets)


class TrainStepsTests(unittest.TestCase):
    def test_repeated_training_on_one_batch_lowers_loss(self) -> None:
        set_random_seed(7)
        model = TinyLanguageModel(22, 16, 64, number_of_blocks=1)
        batch = NextTokenBatch(
            input_ids=torch.tensor([[1, 4, 5, 6], [1, 4, 5, 7]]),
            target_ids=torch.tensor([[4, 5, 6, 2], [4, 5, 7, 2]]),
        )

        losses = train_steps(
            model,
            [batch],
            number_of_steps=30,
            learning_rate=0.01,
        )

        self.assertEqual(len(losses), 30)
        self.assertLess(losses[-1], losses[0] * 0.25)

    def test_training_is_reproducible_with_the_same_seed(self) -> None:
        batch = NextTokenBatch(
            input_ids=torch.tensor([[1, 4, 5]]),
            target_ids=torch.tensor([[4, 5, 2]]),
        )
        histories = []
        for _ in range(2):
            set_random_seed(11)
            model = TinyLanguageModel(22, 16, 64, number_of_blocks=1)
            histories.append(
                train_steps(
                    model,
                    [batch],
                    number_of_steps=3,
                    learning_rate=0.01,
                )
            )
        self.assertEqual(histories[0], histories[1])

    def test_empty_batches_are_rejected(self) -> None:
        model = TinyLanguageModel(22, 16, 64)
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            train_steps(model, [], number_of_steps=1, learning_rate=0.01)


class EpochTrainingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.batch = NextTokenBatch(
            input_ids=torch.tensor([[1, 4, 5, 6], [1, 4, 5, 7]]),
            target_ids=torch.tensor([[4, 5, 6, 2], [4, 5, 7, 2]]),
        )

    def test_evaluation_restores_training_mode_and_has_no_gradients(self) -> None:
        model = TinyLanguageModel(22, 16, 64, number_of_blocks=1)
        model.train()
        loss = evaluate_loss(model, [self.batch])
        self.assertGreater(loss, 0)
        self.assertTrue(model.training)
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))

    def test_epochs_record_train_and_validation_metrics(self) -> None:
        set_random_seed(7)
        model = TinyLanguageModel(22, 16, 64, number_of_blocks=1)
        history = train_epochs(
            model,
            [self.batch],
            [self.batch],
            number_of_epochs=2,
            learning_rate=0.01,
        )
        self.assertEqual([record.epoch for record in history], [1, 2])
        self.assertEqual([record.step for record in history], [1, 2])
        self.assertLess(history[-1].train_loss, history[0].train_loss)
        self.assertLess(history[-1].validation_loss, history[0].validation_loss)
        self.assertEqual([record.tokens_processed for record in history], [8, 16])
        self.assertTrue(all(record.tokens_per_second > 0 for record in history))
        self.assertTrue(all(record.peak_memory_bytes is None for record in history))

    def test_metrics_are_appended_as_json_lines(self) -> None:
        record = EpochMetrics(1, 3, 2.5, 2.7, 0.001, 1.25)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.jsonl"
            append_metrics(path, record)
            append_metrics(path, record)
            rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["validation_loss"], 2.7)


if __name__ == "__main__":
    unittest.main()
