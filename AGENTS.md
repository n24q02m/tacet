# Agent Collaboration

Instructions for AI assistants working on TACET (v2), a self-distilling
neuro-symbolic cascade with auditable Datalog proof trees. Earlier v1 modules
(causal, bi-temporal, FCA, serve, experimental) are frozen on tag `v1.8.16` and
branch `archive/v1-zenodo-v11`.

## Quick Reference

- Language: Python 3.13 (library supports 3.11+)
- Package: `tacet` (src layout under `src/tacet/`)
- Setup: `mise run setup` or `uv sync --all-extras`
- Test: `uv run pytest -m "not slow and not gpu"`
- Lint: `uv run ruff check .` and `uv run ruff format --check .`
- README count sync: `uv run python scripts/check_readme_test_count.py`
- Auto-fix: `uv run ruff check --fix . && uv run ruff format .`

## Package Layout

TACET routes each query to the cheapest tier of a three-tier cascade and distils
the expensive teacher's knowledge down into the cheap tiers online.

- `core/` — `WorldGraph` (typed labeled-property graph), typed `Ontology`, and
  the forward-chaining Datalog `RuleEngine` (`symbolic.py`) with machine-checkable
  proof trees (`RuleEngine.derivations()`, `entails()`).
- `tiers/` — modular tier protocol (`Tier`, `TierResult` in `base.py`),
  `SymbolicTier` (`symbolic.py`), `KGETier` (`kge.py`), `LLMTier` (`llm.py`),
  and `EntailmentGate` (`gate.py`).
- `kge/` — Tier-2 knowledge-graph embeddings: `ComplEx` link prediction on NumPy
  (`kge.py`), optional PyTorch backend (`kge_torch.py`), and text-attributed
  variant (`kge_textual.py`).
- `distill/` — the online distillation loop (`Distiller` in `distill.py`): fact
  write-back, KGE augmentation, AMIE-style Horn rule mining (`amie.py`),
  compliance rule mining (`compliance_miner.py`), plus offline Tier-4 SFT export
  (`export.py`) and QLoRA evaluation harness (`tier4_runner.py`).
- `llm/` — Tier-3 teacher abstractions (`Teacher`, `OracleTeacher`,
  `CallableTeacher`, `Narrator` in `teacher.py`), metering (`metering.py`), and
  real-LLM / compliance adapters (`teachers/llm.py`, `teachers/compliance.py`).
- `cascade/` — cost constants & hyperparameters (`TIER_COST`, `TIER_LATENCY_MS`,
  `CascadeConfig` in `config.py`) and the `TACET` cascade router (`router.py`).
- `eval/` — benchmark generator (`benchmark.py`), baseline systems (`baselines.py`),
  process-parallel experiment grid (`experiment.py`), auditability metrics
  (`eval_audit.py`), rule precision (`rule_precision.py`), unseen-entity eval
  (`unseen.py`), and reporting metrics (`metrics.py`).
- `data/` — dataset loaders (`metaqa.py`, `proofwriter.py`, `privaci.py`,
  `privaci_graph.py`, `privaci_vocab.py` / `privaci_vocab.json`) and curated
  `worldgeo.json`.
- `cli/` — command-line entry point (`tacet` / `tacet demo` / `tacet experiment`
  in `__init__.py`).

## Conventions

- Match the existing style of each file. TACET uses upper-case index names
  (`H`, `T`, `R`, `X`, `A`, `B`) in the KGE and rule modules to mirror
  mathematical notation; these are whitelisted in `pyproject.toml` per-file
  ruff ignores. Do not "fix" them.
- Keep changes surgical: every changed line should trace to the task. No
  drive-by refactors.
- New behavior needs a test under `tests/` (mirrors the module path).

## Commit Convention

Only two prefixes are allowed for human commits:

- `feat:` — new features
- `fix:` — bug fixes

`chore(release):` is reserved for the automated python-semantic-release commit.
Do not use `chore`, `docs`, `refactor`, `ci`, `build`, `style`, `test`, or `perf`
prefixes, and never use the `!` breaking-change indicator.
