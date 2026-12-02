# TACET v2 Experiments

TACET v1 / Zenodo v11 experiment scripts and raw outputs are preserved on branch
`archive/v1-zenodo-v11` (tag `v1.8.16`, DOI `10.5281/zenodo.22967233`).

This directory contains the TACET v2 Tier-4 QLoRA distillation harness
(`run_tier4_qlora.py`, `colab_tier4_wave_b.ipynb`) using Polars and JSONL.

## Tier-4 Wave B QLoRA Outcome (`Qwen/Qwen3-1.7B`, 3 seeds)

Documented negative result (`NO-GO`):

- **Arm A (`answer_only`):** `0.400` overall exact match (`0.664` deductive exact match, `0.978` deductive entailment).
- **Arm B (`proof_grounded`):** `0.348` overall exact match (`-0.052` vs. Arm A; `0.966` deductive entailment, trailing Arm A).
- **Arm C (`proof_abstain`):** triggers selective-abstention collapse, refusing `54.4%` (`87/160`) of answerable deductive queries (`0.268` deductive exact match).

See [`docs/reproduce.md`](../docs/reproduce.md) (Section 2.3) for exact dry-run and GPU reproduction commands.
