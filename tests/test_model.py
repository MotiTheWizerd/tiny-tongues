import unittest

import torch

from tiny_tongues.model import (
    AttentionBlock,
    CausalSelfAttentionHead,
    FeedForward,
    InputEmbedding,
    TokenEmbedding,
    TinyLanguageModel,
    TransformerBlock,
)


class TokenEmbeddingTests(unittest.TestCase):
    def test_output_adds_embedding_dimension(self) -> None:
        layer = TokenEmbedding(vocabulary_size=22, embedding_size=16)
        token_ids = torch.tensor([[1, 2, 3], [3, 2, 1]])
        self.assertEqual(layer(token_ids).shape, (2, 3, 16))

    def test_same_token_selects_same_vector(self) -> None:
        layer = TokenEmbedding(vocabulary_size=22, embedding_size=16)
        vectors = layer(torch.tensor([6, 10, 6]))
        self.assertTrue(torch.equal(vectors[0], vectors[2]))
        self.assertFalse(torch.equal(vectors[0], vectors[1]))

    def test_embedding_receives_gradients(self) -> None:
        layer = TokenEmbedding(vocabulary_size=22, embedding_size=16)
        layer(torch.tensor([1, 2, 3])).sum().backward()
        self.assertIsNotNone(layer.table.weight.grad)


class InputEmbeddingTests(unittest.TestCase):
    def test_output_shape_is_unchanged(self) -> None:
        layer = InputEmbedding(22, 16, maximum_sequence_length=64)
        self.assertEqual(layer(torch.tensor([[1, 2, 3]])).shape, (1, 3, 16))

    def test_same_token_at_different_positions_has_different_vector(self) -> None:
        layer = InputEmbedding(22, 16, maximum_sequence_length=64)
        vectors = layer(torch.tensor([[6, 6]]))
        self.assertFalse(torch.equal(vectors[0, 0], vectors[0, 1]))

    def test_sequence_cannot_exceed_position_table(self) -> None:
        layer = InputEmbedding(22, 16, maximum_sequence_length=2)
        with self.assertRaisesRegex(ValueError, "exceeds maximum"):
            layer(torch.tensor([[1, 2, 3]]))

    def test_both_tables_receive_gradients(self) -> None:
        layer = InputEmbedding(22, 16, maximum_sequence_length=64)
        layer(torch.tensor([[1, 2, 3]])).sum().backward()
        self.assertIsNotNone(layer.tokens.table.weight.grad)
        self.assertIsNotNone(layer.positions.weight.grad)


class CausalSelfAttentionHeadTests(unittest.TestCase):
    def test_output_shape_matches_input_shape(self) -> None:
        layer = CausalSelfAttentionHead(embedding_size=16, maximum_sequence_length=64)
        vectors = torch.randn(2, 5, 16)
        self.assertEqual(layer(vectors).shape, vectors.shape)

    def test_future_positions_cannot_affect_earlier_outputs(self) -> None:
        torch.manual_seed(7)
        layer = CausalSelfAttentionHead(embedding_size=16, maximum_sequence_length=64)
        original = torch.randn(1, 5, 16)
        future_changed = original.clone()
        future_changed[:, 3:] = torch.randn(1, 2, 16)

        original_output = layer(original)
        changed_output = layer(future_changed)

        self.assertTrue(
            torch.allclose(original_output[:, :3], changed_output[:, :3])
        )
        self.assertFalse(
            torch.allclose(original_output[:, 3:], changed_output[:, 3:])
        )

    def test_attention_parameters_receive_gradients(self) -> None:
        layer = CausalSelfAttentionHead(embedding_size=16, maximum_sequence_length=64)
        layer(torch.randn(2, 5, 16)).sum().backward()
        for parameter in layer.parameters():
            self.assertIsNotNone(parameter.grad)

    def test_sequence_cannot_exceed_mask(self) -> None:
        layer = CausalSelfAttentionHead(embedding_size=16, maximum_sequence_length=2)
        with self.assertRaisesRegex(ValueError, "exceeds maximum"):
            layer(torch.randn(1, 3, 16))


class AttentionBlockTests(unittest.TestCase):
    def test_output_shape_matches_input_shape(self) -> None:
        block = AttentionBlock(embedding_size=16, maximum_sequence_length=64)
        vectors = torch.randn(2, 5, 16)
        self.assertEqual(block(vectors).shape, vectors.shape)

    def test_residual_preserves_input_when_attention_is_zero(self) -> None:
        block = AttentionBlock(embedding_size=16, maximum_sequence_length=64)
        with torch.no_grad():
            for parameter in block.attention.parameters():
                parameter.zero_()
        vectors = torch.randn(2, 5, 16)
        self.assertTrue(torch.equal(block(vectors), vectors))

    def test_normalization_and_attention_receive_gradients(self) -> None:
        block = AttentionBlock(embedding_size=16, maximum_sequence_length=64)
        block(torch.randn(2, 5, 16)).sum().backward()
        for parameter in block.parameters():
            self.assertIsNotNone(parameter.grad)


class FeedForwardTests(unittest.TestCase):
    def test_output_shape_matches_input_shape(self) -> None:
        layer = FeedForward(embedding_size=16)
        vectors = torch.randn(2, 5, 16)
        self.assertEqual(layer(vectors).shape, vectors.shape)

    def test_positions_are_processed_independently(self) -> None:
        torch.manual_seed(7)
        layer = FeedForward(embedding_size=16)
        original = torch.randn(1, 5, 16)
        one_position_changed = original.clone()
        one_position_changed[:, 2] = torch.randn(16)

        original_output = layer(original)
        changed_output = layer(one_position_changed)

        self.assertTrue(
            torch.equal(original_output[:, :2], changed_output[:, :2])
        )
        self.assertTrue(
            torch.equal(original_output[:, 3:], changed_output[:, 3:])
        )
        self.assertFalse(
            torch.equal(original_output[:, 2], changed_output[:, 2])
        )

    def test_all_parameters_receive_gradients(self) -> None:
        layer = FeedForward(embedding_size=16)
        layer(torch.randn(2, 5, 16)).sum().backward()
        for parameter in layer.parameters():
            self.assertIsNotNone(parameter.grad)


class TransformerBlockTests(unittest.TestCase):
    def test_output_shape_matches_input_shape(self) -> None:
        block = TransformerBlock(embedding_size=16, maximum_sequence_length=64)
        vectors = torch.randn(2, 5, 16)
        self.assertEqual(block(vectors).shape, vectors.shape)

    def test_residual_paths_preserve_input_when_sublayers_are_zero(self) -> None:
        block = TransformerBlock(embedding_size=16, maximum_sequence_length=64)
        with torch.no_grad():
            for parameter in block.attention.parameters():
                parameter.zero_()
            for parameter in block.feed_forward.parameters():
                parameter.zero_()
        vectors = torch.randn(2, 5, 16)
        self.assertTrue(torch.equal(block(vectors), vectors))

    def test_future_positions_cannot_affect_earlier_outputs(self) -> None:
        torch.manual_seed(7)
        block = TransformerBlock(embedding_size=16, maximum_sequence_length=64)
        original = torch.randn(1, 5, 16)
        future_changed = original.clone()
        future_changed[:, 3:] = torch.randn(1, 2, 16)

        original_output = block(original)
        changed_output = block(future_changed)

        self.assertTrue(
            torch.allclose(original_output[:, :3], changed_output[:, :3])
        )

    def test_all_parameters_receive_gradients(self) -> None:
        block = TransformerBlock(embedding_size=16, maximum_sequence_length=64)
        block(torch.randn(2, 5, 16)).sum().backward()
        for parameter in block.parameters():
            self.assertIsNotNone(parameter.grad)


class TinyLanguageModelTests(unittest.TestCase):
    def test_produces_one_vocabulary_score_per_position(self) -> None:
        model = TinyLanguageModel(
            vocabulary_size=22,
            embedding_size=16,
            maximum_sequence_length=64,
            number_of_blocks=2,
        )
        token_ids = torch.tensor([[1, 2, 3], [3, 2, 1]])
        self.assertEqual(model(token_ids).shape, (2, 3, 22))

    def test_configured_number_of_blocks_is_created(self) -> None:
        model = TinyLanguageModel(22, 16, 64, number_of_blocks=3)
        self.assertEqual(len(model.blocks), 3)

    def test_future_tokens_cannot_affect_earlier_logits(self) -> None:
        torch.manual_seed(7)
        model = TinyLanguageModel(22, 16, 64, number_of_blocks=2)
        original = torch.tensor([[1, 2, 3, 4, 5]])
        future_changed = torch.tensor([[1, 2, 3, 9, 10]])

        original_logits = model(original)
        changed_logits = model(future_changed)

        self.assertTrue(
            torch.allclose(original_logits[:, :3], changed_logits[:, :3])
        )

    def test_all_parameters_receive_gradients(self) -> None:
        model = TinyLanguageModel(22, 16, 64, number_of_blocks=2)
        model(torch.tensor([[1, 2, 3], [3, 2, 1]])).sum().backward()
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)

    def test_number_of_blocks_must_be_positive(self) -> None:
        with self.assertRaisesRegex(ValueError, "blocks must be positive"):
            TinyLanguageModel(22, 16, 64, number_of_blocks=0)


if __name__ == "__main__":
    unittest.main()
