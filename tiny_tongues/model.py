"""Neural components for Tiny Tongues, introduced one stage at a time."""

import math
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class ModelConfig:
    vocabulary_size: int
    embedding_size: int
    maximum_sequence_length: int
    number_of_blocks: int = 1
    expansion_factor: int = 4
    number_of_heads: int = 1


class TokenEmbedding(nn.Module):
    """Map each discrete token ID to a learnable dense vector."""

    def __init__(self, vocabulary_size: int, embedding_size: int) -> None:
        super().__init__()
        if vocabulary_size <= 0 or embedding_size <= 0:
            raise ValueError("embedding dimensions must be positive")
        self.table = nn.Embedding(vocabulary_size, embedding_size)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.table(token_ids)


class InputEmbedding(nn.Module):
    """Combine token identity with learned absolute position."""

    def __init__(
        self,
        vocabulary_size: int,
        embedding_size: int,
        maximum_sequence_length: int,
    ) -> None:
        super().__init__()
        if maximum_sequence_length <= 0:
            raise ValueError("maximum sequence length must be positive")
        self.tokens = TokenEmbedding(vocabulary_size, embedding_size)
        self.positions = nn.Embedding(maximum_sequence_length, embedding_size)
        self.maximum_sequence_length = maximum_sequence_length

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        if token_ids.ndim != 2:
            raise ValueError("token IDs must have shape (batch, sequence)")
        sequence_length = token_ids.shape[1]
        if sequence_length > self.maximum_sequence_length:
            raise ValueError(
                f"sequence length {sequence_length} exceeds maximum "
                f"{self.maximum_sequence_length}"
            )

        position_ids = torch.arange(sequence_length, device=token_ids.device)
        return self.tokens(token_ids) + self.positions(position_ids)


class CausalSelfAttentionHead(nn.Module):
    """Let one or more heads gather from the current and earlier positions."""

    def __init__(
        self,
        embedding_size: int,
        maximum_sequence_length: int,
        number_of_heads: int = 1,
    ) -> None:
        super().__init__()
        if embedding_size <= 0:
            raise ValueError("embedding size must be positive")
        if maximum_sequence_length <= 0:
            raise ValueError("maximum sequence length must be positive")
        if number_of_heads <= 0:
            raise ValueError("number of heads must be positive")
        if embedding_size % number_of_heads != 0:
            raise ValueError("embedding size must be divisible by number of heads")

        self.query = nn.Linear(embedding_size, embedding_size, bias=False)
        self.key = nn.Linear(embedding_size, embedding_size, bias=False)
        self.value = nn.Linear(embedding_size, embedding_size, bias=False)
        self.output = nn.Linear(embedding_size, embedding_size, bias=False)
        self.embedding_size = embedding_size
        self.number_of_heads = number_of_heads
        self.head_size = embedding_size // number_of_heads
        self.maximum_sequence_length = maximum_sequence_length
        self.register_buffer(
            "causal_mask",
            torch.tril(
                torch.ones(
                    maximum_sequence_length,
                    maximum_sequence_length,
                    dtype=torch.bool,
                )
            ),
        )

    def forward(self, vectors: torch.Tensor) -> torch.Tensor:
        if vectors.ndim != 3:
            raise ValueError("attention input must have shape (batch, sequence, embedding)")
        if vectors.shape[2] != self.embedding_size:
            raise ValueError(
                f"input embedding size {vectors.shape[2]} does not match "
                f"attention embedding size {self.embedding_size}"
            )

        sequence_length = vectors.shape[1]
        if sequence_length > self.maximum_sequence_length:
            raise ValueError(
                f"sequence length {sequence_length} exceeds maximum "
                f"{self.maximum_sequence_length}"
            )

        batch_size, sequence_length, _ = vectors.shape

        def split_heads(projected: torch.Tensor) -> torch.Tensor:
            return projected.view(
                batch_size,
                sequence_length,
                self.number_of_heads,
                self.head_size,
            ).transpose(1, 2)

        queries = split_heads(self.query(vectors))
        keys = split_heads(self.key(vectors))
        values = split_heads(self.value(vectors))
        scores = queries @ keys.transpose(-2, -1)
        scores = scores / math.sqrt(self.head_size)
        mask = self.causal_mask[:sequence_length, :sequence_length]
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        attended = weights @ values
        attended = attended.transpose(1, 2).contiguous().view(
            batch_size,
            sequence_length,
            self.embedding_size,
        )
        return self.output(attended)


class AttentionBlock(nn.Module):
    """Apply pre-normalized causal attention with a residual connection."""

    def __init__(
        self,
        embedding_size: int,
        maximum_sequence_length: int,
        number_of_heads: int = 1,
    ) -> None:
        super().__init__()
        self.normalization = nn.LayerNorm(embedding_size)
        self.attention = CausalSelfAttentionHead(
            embedding_size=embedding_size,
            maximum_sequence_length=maximum_sequence_length,
            number_of_heads=number_of_heads,
        )

    def forward(self, vectors: torch.Tensor) -> torch.Tensor:
        return vectors + self.attention(self.normalization(vectors))


class FeedForward(nn.Module):
    """Transform each sequence position independently through a wider layer."""

    def __init__(self, embedding_size: int, expansion_factor: int = 4) -> None:
        super().__init__()
        if embedding_size <= 0:
            raise ValueError("embedding size must be positive")
        if expansion_factor <= 0:
            raise ValueError("expansion factor must be positive")

        hidden_size = embedding_size * expansion_factor
        self.layers = nn.Sequential(
            nn.Linear(embedding_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, embedding_size),
        )

    def forward(self, vectors: torch.Tensor) -> torch.Tensor:
        return self.layers(vectors)


class TransformerBlock(nn.Module):
    """Combine causal attention and feed-forward processing with residual paths."""

    def __init__(
        self,
        embedding_size: int,
        maximum_sequence_length: int,
        expansion_factor: int = 4,
        number_of_heads: int = 1,
    ) -> None:
        super().__init__()
        self.attention_normalization = nn.LayerNorm(embedding_size)
        self.attention = CausalSelfAttentionHead(
            embedding_size=embedding_size,
            maximum_sequence_length=maximum_sequence_length,
            number_of_heads=number_of_heads,
        )
        self.feed_forward_normalization = nn.LayerNorm(embedding_size)
        self.feed_forward = FeedForward(
            embedding_size=embedding_size,
            expansion_factor=expansion_factor,
        )

    def forward(self, vectors: torch.Tensor) -> torch.Tensor:
        vectors = vectors + self.attention(
            self.attention_normalization(vectors)
        )
        return vectors + self.feed_forward(
            self.feed_forward_normalization(vectors)
        )


class TinyLanguageModel(nn.Module):
    """A decoder-only character language model that produces vocabulary logits."""

    def __init__(
        self,
        vocabulary_size: int,
        embedding_size: int,
        maximum_sequence_length: int,
        number_of_blocks: int = 1,
        expansion_factor: int = 4,
        number_of_heads: int = 1,
    ) -> None:
        super().__init__()
        if number_of_blocks <= 0:
            raise ValueError("number of blocks must be positive")

        self.config = ModelConfig(
            vocabulary_size=vocabulary_size,
            embedding_size=embedding_size,
            maximum_sequence_length=maximum_sequence_length,
            number_of_blocks=number_of_blocks,
            expansion_factor=expansion_factor,
            number_of_heads=number_of_heads,
        )

        self.embedding = InputEmbedding(
            vocabulary_size=vocabulary_size,
            embedding_size=embedding_size,
            maximum_sequence_length=maximum_sequence_length,
        )
        self.blocks = nn.ModuleList(
            TransformerBlock(
                embedding_size=embedding_size,
                maximum_sequence_length=maximum_sequence_length,
                number_of_heads=number_of_heads,
                expansion_factor=expansion_factor,
            )
            for _ in range(number_of_blocks)
        )
        self.final_normalization = nn.LayerNorm(embedding_size)
        self.language_head = nn.Linear(embedding_size, vocabulary_size)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        vectors = self.embedding(token_ids)
        for block in self.blocks:
            vectors = block(vectors)
        vectors = self.final_normalization(vectors)
        return self.language_head(vectors)
