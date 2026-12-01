"""Show how one Luma sentence changes shape at the embedding boundary."""

from pathlib import Path

import torch

from tiny_tongues.model import InputEmbedding
from tiny_tongues.tokenizer import CharacterTokenizer


def main() -> None:
    torch.manual_seed(7)
    tokenizer = CharacterTokenizer.load(Path("artifacts/tokenizer.json"))
    text = "nari ki pa vako lo mira."
    token_ids = torch.tensor([tokenizer.encode(text)], dtype=torch.long)
    embedding = InputEmbedding(
        len(tokenizer.tokens),
        embedding_size=16,
        maximum_sequence_length=64,
    )
    vectors = embedding(token_ids)

    print(f"text:             {text}")
    print(f"token IDs shape:  {tuple(token_ids.shape)}")
    print(f"token table:      {tuple(embedding.tokens.table.weight.shape)}")
    print(f"position table:   {tuple(embedding.positions.weight.shape)}")
    print(f"vectors shape:    {tuple(vectors.shape)}")
    print(f"parameters:       {sum(p.numel() for p in embedding.parameters())}")


if __name__ == "__main__":
    main()
