import tempfile
import unittest
from pathlib import Path

from tiny_tongues.tokenizer import CharacterTokenizer


class TokenizerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tokenizer = CharacterTokenizer.train(["nari ki pa vako lo mira."])

    def test_round_trip(self) -> None:
        text = "nari ki pa vako lo mira."
        self.assertEqual(self.tokenizer.decode(self.tokenizer.encode(text)), text)

    def test_boundaries_are_added(self) -> None:
        encoded = self.tokenizer.encode("nari")
        lookup = self.tokenizer.token_to_id
        self.assertEqual(encoded[0], lookup["<bos>"])
        self.assertEqual(encoded[-1], lookup["<eos>"])

    def test_unknown_character_is_explicit(self) -> None:
        encoded = self.tokenizer.encode("?", boundaries=False)
        self.assertEqual(encoded, [self.tokenizer.token_to_id["<unk>"]])

    def test_saved_tokenizer_is_stable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"
            self.tokenizer.save(path)
            self.assertEqual(CharacterTokenizer.load(path), self.tokenizer)


if __name__ == "__main__":
    unittest.main()
