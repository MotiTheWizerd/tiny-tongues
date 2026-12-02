# Work-machine handoff

Use the stronger Windows machine for CUDA smoke tests and later teacher-dataset
training. Keep the home machine for code, tests, evaluation, and dashboard work.

## 1. Confirm the card and driver first

Open PowerShell and run:

```powershell
nvidia-smi
```

Record the exact GPU name, driver version, and VRAM. Do not choose a PyTorch CUDA
wheel from the remembered card name alone.

## 2. Clone and create the environment

```powershell
git clone https://github.com/MotiTheWizerd/tiny-tongues.git
cd tiny-tongues
py -3.12 -m venv .venv
```

Use the current [official PyTorch selector](https://pytorch.org/get-started/locally/)
for Windows + Pip and the compute platform supported by the installed driver.
Run the selector's command with `\.venv\Scripts\python.exe -m pip` rather than a
global Python. Then install this project:

```powershell
.\.venv\Scripts\python.exe -m pip install -e .
```

## 3. Run the machine-readable readiness check

```powershell
.\.venv\Scripts\python.exe -m tiny_tongues.preflight --require-cuda
```

Exit code 0 means both the NVIDIA driver and PyTorch can see a CUDA device. Exit
code 2 means stop before training; the printed reason distinguishes a missing
driver, a CPU-only PyTorch build, and a CUDA runtime that cannot access the GPU.
Use `--json` when saving the report with experiment notes.

## 4. Verify the repository before spending GPU time

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The original 8,214-parameter checkpoint is intentionally ignored by Git, so a
fresh clone starts with code and the reproducible corpus rather than model
weights. Train a one-epoch architecture smoke under a new run ID before any
long experiment.

## 5. Keep the first GPU run small

```powershell
.\.venv\Scripts\python.exe -m tiny_tongues.train_baseline `
  --run-id windows-gpu-smoke `
  --number-of-heads 4 `
  --epochs 1 `
  --device cuda
```

Only after that run completes, reloads, and appears in Tiny Tongues Lab should
we try the 9.5M-parameter architecture. That larger model is not scientifically
useful on the 324-row baseline corpus; it waits for the larger controlled teacher
datasets.

## 6. Start the Lab when useful

Backend:

```powershell
.\.venv\Scripts\python.exe -m tiny_tongues.serve_lab
```

Frontend, in a second PowerShell window:

```powershell
cd lab
npm ci
npm run dev
```

### Dataset Editor teacher connection

The Dataset Editor loads OpenRouter's public text model catalog. To generate
with a selected model, set `OPENROUTER_API_KEY` in the Lab backend's environment
and restart it. The key stays on the backend.

For a fixed model on another OpenAI-compatible provider, set these backend
environment variables and restart it:

- `TINY_TONGUES_TEACHER_URL` — the provider's full OpenAI-compatible Chat
  Completions endpoint.
- `TINY_TONGUES_TEACHER_MODEL` — the provider's model ID.
- `TINY_TONGUES_TEACHER_API_KEY` — the server-side bearer credential.

Create a named dataset in the editor, then add approved `user`/`assistant`
pairs from each batch. Datasets are stored in the current browser. Download a
dataset as one JSONL file. The existing Run setup still expects a prepared
corpus with a manifest and train, validation, and test splits.

For the addition-discovery experiment, select a saved dataset and choose
**Run addition pilot** in the Dataset Editor. The Lab checks the saved snapshot,
builds one-arrival training and validation splits, and creates a separate
group-arrival test. The editor reports skipped rows and generated-answer scores.
The run's loss history appears in Monitor.
