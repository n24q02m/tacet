# TACET

**A self-distilling neuro-symbolic cascade that amortises LLM cost across knowledge-graph QA and regulatory-compliance checking, with auditable Datalog proof trees.**

[![CI](https://img.shields.io/github/actions/workflow/status/n24q02m/tacet/ci.yml?branch=main&label=CI)](https://github.com/n24q02m/tacet/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/n24q02m/tacet/graph/badge.svg)](https://codecov.io/gh/n24q02m/tacet)
[![License](https://img.shields.io/github/license/n24q02m/tacet)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20621240.svg)](https://doi.org/10.5281/zenodo.20621240)

[![Python](https://img.shields.io/badge/python-3.13-blue?logo=python&logoColor=white)](https://www.python.org)
[![semantic-release](https://img.shields.io/badge/semantic--release-python-e10079?logo=semantic-release)](https://github.com/python-semantic-release/python-semantic-release)
[![Renovate](https://img.shields.io/badge/renovate-enabled-brightgreen?logo=renovate)](https://renovatebot.com)

<!-- BEGIN: AUTO-GENERATED-CROSS-PROMO -->
<details>
  <summary><strong>Sister projects from n24q02m</strong> (click to expand)</summary>

| Project | Tagline | Tag |
|---|---|---|
| [agent-chat-plugin](https://github.com/n24q02m/agent-chat-plugin) | Peer AI agents chat in a shared folder — no human relay, no orchestrator, wor... | Tooling |
| [better-code-review-graph](https://github.com/n24q02m/better-code-review-graph) | Knowledge graph for token-efficient code reviews -- semantic search and call-... | MCP |
| [better-drive](https://github.com/n24q02m/better-drive) | 2-way Google Drive sync with .driveignore filter — rclone engine, Windows tray | Tooling |
| [better-email-mcp](https://github.com/n24q02m/better-email-mcp) | IMAP/SMTP email for AI agents -- read, send, organize folders, and manage att... | MCP |
| [better-godot-mcp](https://github.com/n24q02m/better-godot-mcp) | Composite MCP server for Godot Engine -- 17 composite tools for AI-assisted g... | MCP |
| [better-notion-mcp](https://github.com/n24q02m/better-notion-mcp) | Markdown-first Notion for AI agents -- pages, databases, blocks, and comments... | MCP |
| [better-semantic-release](https://github.com/n24q02m/better-semantic-release) | Drop-in python-semantic-release fork with built-in release-safety guards (orp... | Tooling |
| [better-telegram-mcp](https://github.com/n24q02m/better-telegram-mcp) | Telegram for AI agents -- messages, chats, media, and contacts across both bo... | MCP |
| [better-workspace-mcp](https://github.com/n24q02m/better-workspace-mcp) | Google Workspace MCP server (Docs/Drive/Calendar/Gmail/Sheets/Slides/Tasks/Ch... | MCP |
| [claude-plugins](https://github.com/n24q02m/claude-plugins) | Claude Code plugin marketplace for the n24q02m MCP servers -- install web sea... | Marketplace |
| [imagine-mcp](https://github.com/n24q02m/imagine-mcp) | Image and video understanding + generation for AI agents -- across Gemini, Op... | MCP |
| [jules-task-archiver](https://github.com/n24q02m/jules-task-archiver) | Chrome Extension for bulk operations on Jules tasks via batchexecute API -- a... | Tooling |
| [mcp-core](https://github.com/n24q02m/mcp-core) | Shared foundation for building MCP servers -- Streamable HTTP transport, OAut... | MCP |
| [mnemo-mcp](https://github.com/n24q02m/mnemo-mcp) | Persistent AI memory with hybrid search and embedded sync. Open, free, unlimi... | MCP |
| [qwen3-embed](https://github.com/n24q02m/qwen3-embed) | Lightweight Qwen3 text embedding and reranking via ONNX Runtime and GGUF | Library |
| [skret](https://github.com/n24q02m/skret) | Secrets without the server. | CLI |
| [tacet](https://github.com/n24q02m/tacet) | A self-distilling neuro-symbolic cascade that amortises LLM cost across knowl... | Tooling |
| [web-core](https://github.com/n24q02m/web-core) | Shared web infrastructure package for search, scraping, HTTP security, and st... | Library |
| [wet-mcp](https://github.com/n24q02m/wet-mcp) | Open-source MCP server for AI agents: web search, content extraction, and lib... | MCP |

</details>
<!-- END: AUTO-GENERATED-CROSS-PROMO -->

## Table of contents

- [Reproduce the v11 paper](#reproduce-the-v11-paper)
- [Why it matters](#why-it-matters)
- [Install](#install)
- [Quickstart](#quickstart)
- [Try it](#try-it)
- [Modules (TACET v2 core)](#modules-tacet-v2-core)
- [Results and documented negative findings](#results-and-documented-negative-findings)
- [Limitations](#limitations)
- [License](#license)

> **Looking for the published v11 paper code & experiment grid?**
> This `main` branch contains the streamlined **TACET v2** core and Tier-4 distillation harness.
> The exact frozen codebase, scripts (`experiments/analyze.py`, `experiments/run_metaqa.py`, `experiments/run_proofwriter.py`, `experiments/run_audit_eval.py`), and LaTeX source (`paper/arxiv-v11/`) for the published **v11** Zenodo preprint (arXiv source `paper/arxiv-v11/`, [doi:10.5281/zenodo.22967233](https://doi.org/10.5281/zenodo.22967233), concept DOI [doi:10.5281/zenodo.20621240](https://doi.org/10.5281/zenodo.20621240)) are preserved verbatim at tag **`v1.8.16`** and branch **`archive/v1-zenodo-v11`**:
>
> ```bash
> git checkout v1.8.16   # or: git checkout origin/archive/v1-zenodo-v11
> ```

TACET answers knowledge-graph questions through a **three-tier cascade** —
deterministic Datalog rules, a learned graph embedding, and an LLM — and
**distils the LLM's reasoning down into the cheap tiers as it runs**. The
blended cost per query falls toward the symbolic floor while answers stay
explainable and, on the symbolic tier, provably sound.

**TACET** is the system; the paper is
*"Cost-Amortised Reasoning via Self-Distilling Neuro-Symbolic Cascades:
From Knowledge-Graph QA to Regulatory-Compliance Checking."*
Canonical archival PDF: [doi:10.5281/zenodo.22967233](https://doi.org/10.5281/zenodo.22967233)
(concept DOI [doi:10.5281/zenodo.20621240](https://doi.org/10.5281/zenodo.20621240)).

```text
            query
              |
   +----------v-----------+  Tier 1 · SYMBOLIC   sound, explainable, ~$1e-4/query
   | deductive rule engine|  forward-chaining closure + provenance proofs
   +----------+-----------+  abstains when it cannot prove an answer
              | abstain
   +----------v-----------+  Tier 2 · KGE        learned, calibrated, ~$1e-3/query
   |  ComplEx link pred.  |  predicts missing edges; ontology-verified
   +----------+-----------+  abstains below a confidence threshold
              | abstain
   +----------v-----------+  Tier 3 · LLM TEACHER answers anything, ~$5e-2/query
   |   LLM (or oracle)    |  -- distils --> facts, rules, KGE data --> Tiers 1-2
   +----------------------+
```

## Reproduce the v11 paper

To reproduce the full 8-seed synthetic KGQA grid from the published **v11**
Zenodo preprint (and access the frozen MetaQA, PrivaCI-Bench, and ProofWriter
runners), check out tag **`v1.8.16`** (or branch **`archive/v1-zenodo-v11`**)
first (switch back with `git switch main` for TACET v2):

```bash
git checkout v1.8.16
uv sync --all-extras
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  uv run python -m tacet.eval.experiment --out experiments/results --seeds 8
uv run python experiments/analyze.py --results experiments/results --out paper
```

See [`docs/reproduce.md`](docs/reproduce.md) on `main` for an overview of
both the frozen v11 paper commands and the TACET v2 core & Tier-4 harness
(and `docs/reproduce.md` inside tag `v1.8.16` for the full E1–E22 / MetaQA /
PrivaCI-Bench sweep flags).

## Why it matters

Production KG/RAG assistants send **every** question to an LLM. Yet most of a
real workload is repetitive and structurally regular — exactly what cheap,
deterministic machinery can handle. TACET routes each query to the cheapest
tier that can answer it, and the **distillation loop** moves knowledge *down*
the stack over time:

- **Fact write-back** — a teacher answer becomes a graph edge (exact repeats -> Tier 1).
- **Rule synthesis** — an AMIE-style miner induces Horn rules from teacher
  answers, so a whole *pattern* — not just one fact — drops to the sound Tier 1.
- **KGE augmentation** — teacher facts join the embedding's training set.

Rule synthesis is what lets TACET beat a cache **when the teacher is good
enough**: a synthesised rule answers **unseen** entities, whereas a cache only
answers exact repeats. This advantage is teacher-quality-gated — under a noisy
teacher no installable rule is recovered and the cascade ties the cache (see
the paper).

## Install

Requires Python 3.11+ (Python 3.13 in CI).

```bash
pip install -e .                       # core (numpy only)
pip install -e ".[experiments]"        # + polars/matplotlib/scipy/pyarrow/structlog
pip install -e ".[torch]"              # + PyTorch for the GPU KGE backend
pip install -e ".[llm]"                # + google-genai / openai / httpx for real LLM teachers
pip install -e ".[nlbaseline]"         # + sentence-transformers for NL retrieval baselines
pip install -e ".[all]"                # all optional extras
```

Or with `uv`:

```bash
uv sync --all-extras
```

## Quickstart

```python
from tacet import TACET, WorldGraph, Ontology
from tacet.llm.teacher import CallableTeacher

kg = WorldGraph.from_json("mygraph.json")  # or .from_triples([...]) / .from_csv(...)
onto = Ontology.induce(kg)  # or hand-build a typed ontology
ak = TACET(kg, onto, teacher=CallableTeacher(my_llm_fn))
ak.warmup()  # compile rules, train the KGE tier

ans = ak.ask("France", "located_in")  # -> Answer(tier, answers, proof, cost)
print(ans.tier, ans.answers, ans.cost)

for head, rel in workload:
    ak.ask(head, rel)
ak.consolidate()  # absorb what the teacher taught
print(ak.report())
```

`CallableTeacher` wraps any `(head, relation) -> list[str]` function — that is
the single integration point for a real LLM (Gemini, Grok, GPT, etc.).

## Try it

```bash
uv run tacet demo                   # 5 systems on a synthetic benchmark
uv run python examples/real_kg_demo.py  # the cascade on a real geography KG
uv run python examples/quickstart.py    # the API in 20 lines
uv run --all-extras pytest -q       # 286 tests
```

## Modules (TACET v2 core)

The `main` branch keeps the core cascade, distillation, evaluation, and Tier-4
export/gating modules (legacy v1 experimental/service modules remain frozen on
`archive/v1-zenodo-v11` / `v1.8.16`):

| Module | Role |
|---|---|
| `core/graph.py` | `WorldGraph` — typed labeled-property graph + loaders |
| `core/ontology.py` | Typed ontology: axioms, validation, Tier-2 verification gate, induction |
| `core/symbolic.py` | Tier 1 — forward-chaining Datalog rule engine, `derivations()`, `entails()`, provenance proofs |
| `tiers/base.py`, `tiers/symbolic.py`, `tiers/kge.py`, `tiers/llm.py` | Pluggable `Tier` protocol and `TierResult` implementations |
| `tiers/gate.py` | `EntailmentGate` deterministic verification wrapper for neural tiers |
| `kge/kge.py`, `kge/kge_torch.py`, `kge/kge_textual.py` | Tier 2 — ComplEx embeddings (NumPy / PyTorch) and textual KGE baseline |
| `llm/teacher.py`, `llm/teachers/llm.py`, `llm/teachers/compliance.py`, `llm/metering.py` | Tier 3 — LLM teacher adapters, compliance teacher, and cost metering |
| `distill/distill.py`, `distill/amie.py`, `distill/compliance_miner.py` | Online distillation: fact write-back, AMIE-style Horn rule mining, compliance rule miner |
| `distill/export.py`, `distill/tier4_runner.py` | Tier-4 entity-disjoint SFT exporter and QLoRA evaluation harness |
| `cascade/router.py`, `cascade/config.py` | `TACET` — pluggable cascade router, configuration, and consolidation |
| `eval/benchmark.py`, `eval/baselines.py`, `eval/experiment.py`, `eval/unseen.py`, `eval/metrics.py`, `eval/eval_audit.py`, `eval/rule_precision.py` | Synthetic KGQA grid, unseen-entity benchmark, baselines, entailment and auditability metrics |
| `data/metaqa.py`, `data/privaci.py`, `data/proofwriter.py` | Dataset loaders for MetaQA, PrivaCI-Bench GDPR compliance, and ProofWriter |
| `cli/__init__.py` | `tacet` CLI entry point (`tacet demo`) |

## Results and documented negative findings

- **Published v11 paper (`v1.8.16` / Zenodo `10.5281/zenodo.22967233`):**
  - Controlled synthetic KGQA (8 seeds): `0.981` accuracy at `~3.9x` lower
    simulated blended cost than LLM-only, beating exact-match caching via
    generalising Horn rules.
  - MetaQA (43k entities, Grok 4.3, 3 seeds): `2.8x` (1-hop) and `5.1x` (2-hop)
    measured LLM-dollar amortisation via answer reuse; rule distillation over
    caching is teacher-quality-gated. Across eleven 2026 frontier teachers,
    sweeping the installation threshold yields `81–86%` fewer calls in `10/11`
    models once self-loop enumeration is guarded, while label-free promotion is
    documented as inert.
  - PrivaCI-Bench GDPR compliance (3 frontier teachers, 3 seeds): `1.5–2.1x`
    measured cost amortisation via online rule generalisation (`~1.1x` cache).
- **TACET v2 Tier-4 QLoRA evaluation (`experiments/run_tier4_qlora.py`, `Qwen/Qwen3-1.7B`, 3 seeds):**
  Documented negative result (preregistered gate failed): proof-grounded SFT
  (`Arm B`) trails answer-only SFT (`Arm A`) on exact match (`0.348` vs
  `0.400`), while proof+abstention SFT (`Arm C`) triggers selective-abstention
  collapse (refusing `54.4%` of answerable deductive queries). See
  [`experiments/README.md`](experiments/README.md).

## Limitations

- The default KGE tier is a CPU NumPy ComplEx implementation (an optional
  PyTorch backend is available via `tacet[torch]`).
- The graph store is in-memory.
- Synthetic benchmarks model the LLM as an optionally noisy oracle to isolate
  routing and distillation dynamics; see the paper's *Limitations* section for
  real-LLM and negative-regime boundaries.

## License

Apache-2.0.
