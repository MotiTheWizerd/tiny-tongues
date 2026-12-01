import unittest

import torch

from tiny_tongues.generation import greedy_generate
from tiny_tongues.model import TinyLanguageModel
from tiny_tongues.tokenizer import CharacterTokenizer


class GreedyGenerationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tokenizer = CharacterTokenizer.train(["na"])
        self.model = TinyLanguageModel(
            vocabulary_size=len(self.tokenizer.tokens),
            embedding_size=8,
            maximum_sequence_length=8,
        )
        with torch.no_grad():
            for parameter in self.model.parameters():
                parameter.zero_()

    def force_token(self, token: str) -> None:
        with torch.no_grad():
            self.model.language_head.bias[self.tokenizer.token_to_id[token]] = 10

    def test_generation_stops_on_eos(self) -> None:
        self.force_token("<eos>")
        result = greedy_generate(self.model, self.tokenizer, prompt="na")
        self.assertEqual(result.text, "na")
        self.assertEqual(result.stop_reason, "eos")
        self.assertEqual(
            result.generated_token_ids,
            (self.tokenizer.token_to_id["<eos>"],),
        )

    def test_generation_appends_greedy_characters(self) -> None:
        self.force_token("a")
        result = greedy_generate(
            self.model,
            self.tokenizer,
            maximum_new_tokens=3,
        )
        self.assertEqual(result.text, "aaa")
        self.assertEqual(result.stop_reason, "maximum_new_tokens")

    def test_generation_restores_model_training_mode(self) -> None:
        self.force_token("<eos>")
        self.model.train()
        greedy_generate(self.model, self.tokenizer)
        self.assertTrue(self.model.training)

    def test_prompt_cannot_exceed_context_window(self) -> None:
        with self.assertRaisesRegex(ValueError, "prompt exceeds"):
            greedy_generate(self.model, self.tokenizer, prompt="nananana")

    def test_context_window_stops_generation(self) -> None:
        self.force_token("a")
        result = greedy_generate(
            self.model,
            self.tokenizer,
            prompt="nanan",
            maximum_new_tokens=8,
        )
        self.assertEqual(result.stop_reason, "maximum_sequence_length")


if __name__ == "__main__":
    unittest.main()
