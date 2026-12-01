# Tiny Tongues

Tiny Tongues is a controlled experiment in how small language models learn from
different teachers and dataset mixtures.

The first milestone deliberately contains no neural network. It defines a tiny,
synthetic language and creates deterministic dataset splits. This gives every
later model exactly the same learning problem.

## Step 1: generate the baseline corpus

```bash
python3 -m tiny_tongues.generate --output data/baseline
python3 -m tiny_tongues.build_tokenizer \
  --corpus data/baseline \
  --output artifacts/tokenizer.json
python3 -m unittest discover -s tests
```

Each JSONL row contains the rendered sentence plus its underlying meaning. The
test split holds out subject/object combinations that do not occur in training,
so later evaluation can distinguish memorization from composition.

The baseline tokenizer operates on characters. That prevents each invented word
from becoming a single opaque ID and keeps tokenization identical across all
future teacher-dataset experiments.

## Step 2: inspect token embeddings

Create a CPU environment and inspect the first neural component:

```bash
uv venv --python 3.12
uv pip install --python .venv/bin/python torch \
  --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m tiny_tongues.inspect_embeddings
```

Token vectors are combined with learned absolute position vectors. Luma v0 uses
a maximum sequence length of 64, leaving room above its current 26-token rows.

## Step 3: causal self-attention

`CausalSelfAttentionHead` projects each input into query, key, and value vectors.
A lower-triangular mask prevents every position from reading future characters,
which preserves the next-character prediction task. Its output has the same
width as its input, ready for later residual connections.

## Step 4: normalized residual attention block

`AttentionBlock` uses the pre-normalization form
`x + attention(layer_norm(x))`. Layer normalization stabilizes the values seen
by attention, while the residual path preserves the original representation and
gives gradients a short route through a future stack of blocks.

## Step 5: position-wise feed-forward network

`FeedForward` expands every token vector from width 16 to 64, applies GELU, and
projects it back to width 16. Unlike attention, it never mixes sequence
positions: it processes each position independently with the same learned
function.

## Step 6: complete transformer block

`TransformerBlock` combines the two operations as
`x + attention(layer_norm(x))`, followed by
`x + feed_forward(layer_norm(x))`. Each sublayer has its own normalization and
residual path. This complete block is the unit that can be stacked to make a
deeper language model.

## Step 7: language-model assembly

`TinyLanguageModel` sends token IDs through token and position embeddings, one
or more transformer blocks, a final layer normalization, and a linear language
head. For every input position the head emits one raw score (logit) per
vocabulary token. Those logits are what the training objective will compare to
the actual next character.

## Step 8: next-token examples and padded batches

`NextTokenDataset` shifts each boundary-marked sentence by one position: inputs
omit the final token and targets omit the first. `NextTokenCollator` pads input
rows with `<pad>` and target rows with `-100`, PyTorch's default ignored target,
so padding never contributes to cross-entropy loss. The collator is a top-level
class so it remains compatible with multiprocessing on Windows.

## Step 9: next-token cross-entropy

`next_token_loss` compares every vocabulary-logit vector with the actual next
token and averages cross-entropy over valid positions. Targets equal to `-100`
are excluded completely. With a 22-token vocabulary, uniform random predictions
produce a reference loss of `ln(22)`, approximately 3.09.

## Step 10: deterministic optimization loop

`train_steps` performs a fixed number of AdamW updates on any iterable of
`NextTokenBatch` objects and returns every observed loss. It moves both model and
batches to an explicit device and supports seeded, reproducible smoke tests. A
one-batch overfitting check establishes that the complete learning path works
before generalization or large-scale training is introduced.

## Step 11: full epochs and experiment metrics

`train_epochs` trains over every batch, then measures token-weighted training and
validation loss without gradients. Seeded data loaders make shuffle order
reproducible. Each epoch can be appended to a JSONL metrics file containing the
epoch, global step, losses, learning rate, elapsed time, cumulative target-token
count, training throughput, and peak CUDA memory; this append-only record is the
live dashboard input. GPU timing synchronizes at epoch boundaries so reported
tokens/second measures completed accelerator work rather than queued kernels.

Run the reproducible CPU/CUDA baseline with:

```bash
.venv/bin/python -m tiny_tongues.train_baseline
```

The command refuses to append to an existing run path, preventing unrelated
experiments from being mixed into one metrics stream.

Every new run also owns an atomically updated `manifest.json`. It records the
run identity, code revision, dataset, model shape and parameter count, training
configuration, Python/PyTorch/device environment, lifecycle status, and latest
epoch metrics. Together with `metrics.jsonl`, `checkpoint.pt`, and the optional
`evaluation.json`, this run directory is the stable file contract consumed by
Tiny Tongues Lab. Start a named run with:

```bash
.venv/bin/python -m tiny_tongues.train_baseline \
  --run-id baseline-001 \
  --run-name "Luma v0 baseline"
```

## Step 12: portable checkpoints

Each epoch atomically replaces a latest checkpoint containing CPU copies of the
model and optimizer tensors, the complete model configuration, tokenizer
vocabulary, seed, epoch, global step, and latest metrics. Loading reconstructs
the model on an explicitly requested device, allowing CPU and CUDA machines to
exchange and resume experiments safely.

## Step 13: deterministic generation

`greedy_generate` starts with `<bos>` plus an optional prompt, repeatedly selects
the highest-logit next character, and stops at `<eos>` or a configured length
limit. It temporarily switches the model to evaluation mode and restores its
previous mode afterward. Generate from a saved checkpoint with:

```bash
.venv/bin/python -m tiny_tongues.speak \\
  --checkpoint artifacts/runs/baseline-checkpoint/checkpoint.pt
```

## Step 14: structured evaluation

The evaluator measures token-weighted loss and exact next-character accuracy on
train, validation, and test. It also forces each held-out subject/object/tense
prefix through greedy generation, strictly parses the completion, and records
grammar validity, preservation of the forced meaning, and clean EOS stopping.
Run it with:

```bash
.venv/bin/python -m tiny_tongues.evaluate_checkpoint \\
  --checkpoint artifacts/runs/baseline-checkpoint/checkpoint.pt \\
  --output artifacts/runs/baseline-checkpoint/evaluation.json
```

## Step 15: Tiny Tongues Lab API

The Lab backend is a deliberately read-only FastAPI service. It lists experiment
manifests and serves lightweight metrics/evaluation JSON without importing a
checkpoint into memory. Training therefore remains independent: stopping or
restarting the dashboard cannot change a run.

```bash
.venv/bin/python -m tiny_tongues.serve_lab
```

The API listens on `http://127.0.0.1:8000` by default. Its primary endpoints are
`/api/experiments`, `/api/experiments/{run_id}`, and independently pollable
`metrics` and `evaluation` subresources. Only GET access is exposed, and the
local Vite origins on ports 5173–5174 are allowed during dashboard development.

The React + TypeScript dashboard lives in `lab/`. In a second terminal:

```bash
cd lab
npm install
npm run dev
```

Vite proxies `/api` to the local FastAPI process. The first dashboard includes a
run picker, live train/validation loss curves, token accuracy, held-out
composition results, generated samples, and the complete reproducibility
identity. It polls the read-only API every five seconds and remains isolated
from the training process.

## Step 16: scalable multi-head configuration

Attention can now split the residual width across any number of equal-sized
heads. The four projection matrices keep their original shapes, so choosing one
head preserves old checkpoints and the exact 8,214-parameter baseline. Head
count changes how different representation subspaces attend; it does not by
itself add parameters.

Model dimensions are CLI options rather than trainer constants. For example,
width 256, 12 blocks, and 8 heads creates a roughly 9.5-million-parameter model:

```bash
.venv/bin/python -m tiny_tongues.train_baseline \
  --run-id gpu-architecture-smoke \
  --embedding-size 256 \
  --number-of-blocks 12 \
  --number-of-heads 8 \
  --epochs 1 \
  --device cuda
```

That command is an architecture smoke test, not a meaningful baseline: the
current 324-row corpus is far too small for a 9.5M-parameter research run. Use
the work GPU only after `nvidia-smi` confirms the card/driver, and scale the
teacher dataset before drawing comparisons from a model this large.

The complete Windows/CUDA sequence is in
[`docs/work-machine.md`](docs/work-machine.md). After installing the official
PyTorch build chosen for that machine, this command gives one explicit readiness
decision and a reason when CUDA is unavailable:

```bash
python -m tiny_tongues.preflight --require-cuda
```
