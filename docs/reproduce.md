# Reproducing TACET Results

This repository separates the **frozen v11 paper codebase** from the
**streamlined TACET v2 core** on `main`. Choose the section below that matches
your goal.

---

## 1. Reproducing the Published v11 Paper (Zenodo `10.5281/zenodo.22967233`)

The exact code, analysis scripts (`experiments/analyze.py`,
`experiments/run_metaqa.py`, `experiments/run_proofwriter.py`,
`experiments/run_audit_eval.py`), and LaTeX source (`paper/arxiv-v11/main.tex`)
behind the published v11 preprint are frozen at tag **`v1.8.16`** and branch
**`archive/v1-zenodo-v11`**.

```bash
git checkout v1.8.16   # or: git checkout origin/archive/v1-zenodo-v11
uv sync --all-extras
```

From `v1.8.16` / `archive/v1-zenodo-v11`, run:

### 1.1 Synthetic KGQA Grid (8 seeds, no external download)

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  uv run python -m tacet.eval.experiment --out experiments/results --seeds 8
uv run python experiments/analyze.py --results experiments/results --out paper
```

### 1.2 ProofWriter Auditability Benchmark (smoke / subset)

Download AllenAI ProofWriter V2020.12.3 into `data/proofwriter/` and run
(see `docs/reproduce.md` in tag `v1.8.16` for full-paper flags):

```bash
uv run python experiments/run_proofwriter.py --split dev --depths 0 1 2 3 5 --limit 300
```

### 1.3 MetaQA Real-LLM Evaluation (smoke / subset)

Clone `https://github.com/yuyuz/MetaQA` into `data/MetaQA` and run a subset
smoke check (requires `--extra llm` and a teacher API key; for the full 3-seed
controlled Grok 4.3 / 11-teacher ladder and PrivaCI-Bench compliance sweeps,
use the full `docs/reproduce.md` checked into tag `v1.8.16`):

```bash
uv run --extra llm python experiments/run_metaqa.py --metaqa-root data/MetaQA --hop 1 --limit 200
```

### 1.4 Compiling the v11 LaTeX Manuscript

```bash
cd paper/arxiv-v11
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
# or: tectonic main.tex
```

See the `docs/reproduce.md` checked into tag `v1.8.16` for the complete
command list covering E1–E22 and PrivaCI-Bench compliance sweeps.

---

## 2. Running TACET v2 Core & Tier-4 Harness on `main`

### 2.1 Environment Setup

```bash
uv sync --all-extras
```

### 2.2 Fast Test Suite and Synthetic Grid

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  uv run --frozen pytest -m "not slow and not gpu" -q

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  uv run --frozen python -m tacet.eval.experiment --out experiments/results --seeds 8
```

### 2.3 Tier-4 Wave B QLoRA Harness (Dry Run & GPU Run)

```bash
# Deterministic CPU dry-run (verifies entity-disjoint export & schema)
uv run --frozen python experiments/run_tier4_qlora.py --dry-run --arms A B C --seeds 0

# Full GPU run (install QLoRA deps outside base extras, or use uv --with):
uv run --frozen --extra experiments --extra torch \
  --with peft --with bitsandbytes --with transformers --with accelerate \
  python experiments/run_tier4_qlora.py \
  --arms A B C --seeds 0 1 2 \
  --model-id Qwen/Qwen3-1.7B --model-revision 70d244cc86cc \
  --max-seq-len 2560 --max-new-tokens 1536 \
  --batch-size 1 --grad-accum 16 --eval-batch-size 8 \
  --output-dir experiments/results/tier4_wave_b
```

Note: The Tier-4 Wave B QLoRA evaluation is a documented negative result
(Arm B trails Arm A on exact match; Arm C exhibits selective-abstention
collapse on answerable deductive queries).
