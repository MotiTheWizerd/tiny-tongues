import unittest

import torch

from tiny_tongues.data import NextTokenBatch
from tiny_tongues.evaluation import (
    evaluate_held_out_completions,
    measure_token_predictions,
    parse_luma_sentence,
)
from tiny_tongues.generation import GenerationResult
from tiny_tongues.language import Example
from tiny_tongues.model import TinyLanguageModel
from tiny_tongues.tokenizer import CharacterTokenizer


class LumaParserTests(unittest.TestCase):
    def test_valid_sentence_is_parsed(self) -> None:
        parsed = parse_luma_sentence("nari ki pa vako lo mira.")
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed.tense, "past")

    def test_unknown_words_and_same_role_noun_are_rejected(self) -> None:
        self.assertIsNone(parse_luma_sentence("nari ki pa nari lo mira."))
        self.assertIsNone(parse_luma_sentence("zori ki pa nari lo mira."))


class TokenPredictionTests(unittest.TestCase):
    def test_metrics_count_only_non_padding_targets(self) -> None:
        model = TinyLanguageModel(8, 8, 16)
        batch = NextTokenBatch(
            input_ids=torch.tensor([[1, 4, 5], [1, 4, 0]]),
            target_ids=torch.tensor([[4, 5, 2], [4, 2, -100]]),
        )
        metrics = measure_token_predictions(model, [batch])
        self.assertEqual(metrics.total_tokens, 5)
        self.assertEqual(metrics.accuracy, metrics.correct_tokens / 5)
        self.assertGreater(metrics.loss, 0)


class HeldOutCompletionTests(unittest.TestCase):
    def test_each_pair_and_tense_is_evaluated_once(self) -> None:
        tokenizer = CharacterTokenizer.train(["vako ki pa pelo lo mira."])
        model = TinyLanguageModel(len(tokenizer.tokens), 8, 64)
        examples = [
            Example("vako", verb, "pelo", tense)
            for verb in ("mira", "danu")
            for tense in ("past", "present")
        ]

        def valid_completion(_model, _tokenizer, *, prompt, **_kwargs):
            text = prompt + "mira."
            return GenerationResult(text, (), (), "eos")

        metrics = evaluate_held_out_completions(
            model,
            tokenizer,
            examples,
            generator=valid_completion,
        )
        self.assertEqual(metrics.total, 2)
        self.assertEqual(metrics.grammatical, 2)
        self.assertEqual(metrics.forced_meaning_preserved, 2)
        self.assertEqual(metrics.ended_on_eos, 2)


if __name__ == "__main__":
    unittest.main()
