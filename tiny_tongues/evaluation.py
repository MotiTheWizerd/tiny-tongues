"""Structured measurements for Luma language acquisition."""

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import torch
from torch import nn

from tiny_tongues.data import TARGET_IGNORE_ID, NextTokenBatch
from tiny_tongues.generation import GenerationResult, greedy_generate
from tiny_tongues.language import Example, NOUNS, TENSES, VERBS
from tiny_tongues.model import TinyLanguageModel
from tiny_tongues.tokenizer import CharacterTokenizer
from tiny_tongues.training import next_token_loss


_TENSE_NAMES = {marker: name for name, marker in TENSES.items()}
_SENTENCE_PATTERN = re.compile(
    rf"^({'|'.join(NOUNS)}) ki ({'|'.join(TENSES.values())}) "
    rf"({'|'.join(NOUNS)}) lo ({'|'.join(VERBS)})\.$"
)


@dataclass(frozen=True)
class ParsedSentence:
    subject: str
    tense: str
    object: str
    verb: str


def parse_luma_sentence(text: str) -> ParsedSentence | None:
    """Parse one strict Luma v0 sentence, rejecting invalid role combinations."""
    match = _SENTENCE_PATTERN.fullmatch(text)
    if match is None:
        return None
    subject, tense_marker, object_, verb = match.groups()
    if subject == object_:
        return None
    return ParsedSentence(subject, _TENSE_NAMES[tense_marker], object_, verb)


@dataclass(frozen=True)
class TokenMetrics:
    loss: float
    accuracy: float
    correct_tokens: int
    total_tokens: int


@torch.no_grad()
def measure_token_predictions(
    model: nn.Module,
    batches: Iterable[NextTokenBatch],
    *,
    device: torch.device | str = "cpu",
) -> TokenMetrics:
    """Measure token-weighted loss and exact next-token accuracy."""
    device = torch.device(device)
    was_training = model.training
    model.eval()
    total_loss = 0.0
    correct_tokens = 0
    total_tokens = 0
    try:
        for batch in batches:
            input_ids = batch.input_ids.to(device)
            target_ids = batch.target_ids.to(device)
            valid = target_ids != TARGET_IGNORE_ID
            valid_count = int(valid.sum().item())
            if valid_count == 0:
                continue
            logits = model(input_ids)
            total_loss += next_token_loss(logits, target_ids).item() * valid_count
            correct_tokens += int(((logits.argmax(dim=-1) == target_ids) & valid).sum())
            total_tokens += valid_count
    finally:
        model.train(was_training)

    if total_tokens == 0:
        raise ValueError("evaluation batches must contain valid targets")
    return TokenMetrics(
        loss=total_loss / total_tokens,
        accuracy=correct_tokens / total_tokens,
        correct_tokens=correct_tokens,
        total_tokens=total_tokens,
    )


@dataclass(frozen=True)
class CompletionCase:
    prompt: str
    generated_text: str
    stop_reason: str
    grammatical: bool
    forced_meaning_preserved: bool


@dataclass(frozen=True)
class CompletionMetrics:
    total: int
    grammatical: int
    forced_meaning_preserved: int
    ended_on_eos: int
    cases: tuple[CompletionCase, ...]


def evaluate_held_out_completions(
    model: TinyLanguageModel,
    tokenizer: CharacterTokenizer,
    examples: Iterable[Example],
    *,
    device: torch.device | str = "cpu",
    generator: Callable[..., GenerationResult] = greedy_generate,
) -> CompletionMetrics:
    """Complete each unique held-out subject/object/tense prefix."""
    meanings = sorted({(e.subject, e.tense, e.object) for e in examples})
    cases: list[CompletionCase] = []
    for subject, tense, object_ in meanings:
        prompt = f"{subject} ki {TENSES[tense]} {object_} lo "
        result = generator(
            model,
            tokenizer,
            prompt=prompt,
            maximum_new_tokens=16,
            device=device,
        )
        parsed = parse_luma_sentence(result.text)
        preserved = (
            parsed is not None
            and parsed.subject == subject
            and parsed.tense == tense
            and parsed.object == object_
        )
        cases.append(
            CompletionCase(
                prompt=prompt,
                generated_text=result.text,
                stop_reason=result.stop_reason,
                grammatical=parsed is not None,
                forced_meaning_preserved=preserved,
            )
        )
    return CompletionMetrics(
        total=len(cases),
        grammatical=sum(case.grammatical for case in cases),
        forced_meaning_preserved=sum(case.forced_meaning_preserved for case in cases),
        ended_on_eos=sum(case.stop_reason == "eos" for case in cases),
        cases=tuple(cases),
    )
