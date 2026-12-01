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
    """Let each position gather information from itself and earlier positions."""

    def __init__(self, embedding_size: int, maximum_sequence_length: int) -> None:
        super().__init__()
        if embedding_size <= 0:
            raise ValueError("embedding size must be positive")
        if maximum_sequence_length <= 0:
            raise ValueError("maximum sequence length must be positive")

        self.query = nn.Linear(embedding_size, embedding_size, bias=False)
        self.key = nn.Linear(embedding_size, embedding_size, bias=False)
        self.value = nn.Linear(embedding_size, embedding_size, bias=False)
        self.output = nn.Linear(embedding_size, embedding_size, bias=False)
        self.embedding_size = embedding_size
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

        queries = self.query(vectors)
        keys = self.key(vectors)
        values = self.value(vectors)
        scores = queries @ keys.transpose(-2, -1)
        scores = scores / math.sqrt(self.embedding_size)
        mask = self.causal_mask[:sequence_length, :sequence_length]
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        return self.output(weights @ values)


class AttentionBlock(nn.Module):
    """Apply pre-normalized causal attention with a residual connection."""

    def __init__(self, embedding_size: int, maximum_sequence_length: int) -> None:
        super().__init__()
        self.normalization = nn.LayerNorm(embedding_size)
        self.attention = CausalSelfAttentionHead(
            embedding_size=embedding_size,
            maximum_sequence_length=maximum_sequence_length,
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
    ) -> None:
        super().__init__()
        self.attention_normalization = nn.LayerNorm(embedding_size)
        self.attention = CausalSelfAttentionHead(
            embedding_size=embedding_size,
            maximum_sequence_length=maximum_sequence_length,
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
