import unittest

from tiny_tongues.language import NOUNS, TENSES, VERBS, all_examples, split_examples


class LanguageTests(unittest.TestCase):
    def test_full_language_size(self) -> None:
        expected = len(NOUNS) * (len(NOUNS) - 1) * len(VERBS) * len(TENSES)
        self.assertEqual(len(all_examples()), expected)

    def test_splits_are_disjoint_and_complete(self) -> None:
        splits = split_examples()
        sets = {name: set(examples) for name, examples in splits.items()}
        self.assertFalse(sets["train"] & sets["validation"])
        self.assertFalse(sets["train"] & sets["test"])
        self.assertFalse(sets["validation"] & sets["test"])
        self.assertEqual(sum(map(len, sets.values())), len(all_examples()))

    def test_held_out_vocabulary_still_exists_in_training(self) -> None:
        train = split_examples()["train"]
        self.assertEqual({example.subject for example in train}, set(NOUNS))
        self.assertEqual({example.object for example in train}, set(NOUNS))
        self.assertEqual({example.verb for example in train}, set(VERBS))
        self.assertEqual({example.tense for example in train}, set(TENSES))


if __name__ == "__main__":
    unittest.main()
