# TACET architecture (v2)

TACET is a self-distilling neuro-symbolic cascade with auditable Datalog proof
trees. It answers knowledge-graph and compliance queries through a three-tier
cascade and distils teacher knowledge down into cheap, sound tiers as a
workload streams. This document maps every live component in `src/tacet/`.

> **v1 archival note:** Earlier v1 modules (causal SCMs, bi-temporal interval
> queries, FCA concept formation, FastAPI `serve`, and `experimental/` world
> models) are preserved for reproducibility of the v11 preprint on tag
> `v1.8.16` and branch `archive/v1-zenodo-v11`.

## The three-tier cascade

The flagship router `TACET` lives in `tacet.cascade.router`. Every query is
routed to the cheapest tier that can answer it; a tier that cannot answer
abstains and the query falls through to the next.

- **Tier 1 — symbolic** (`tacet.tiers.symbolic`, backed by `tacet.core.symbolic`).
  A forward-chaining Datalog engine (`RuleEngine`, `Rule`) computes deductive
  closure over `WorldGraph` and attaches a **machine-checkable proof tree**
  via `RuleEngine.derivations()` / `RuleEngine.entails()` (each step reduces to
  base facts or named rules).
- **Tier 2 — KGE link prediction** (`tacet.tiers.kge`, backed by `tacet.kge`).
  A `ComplEx` model (NumPy backend in `kge.py`, optional PyTorch backend in
  `kge_torch.py`, text-attributed seam in `kge_textual.py`) predicts missing
  edges, checked against ontology constraints and optionally wrapped by
  `EntailmentGate` (`tacet.tiers.gate`). Abstains below `l2_threshold`.
- **Tier 3 — LLM teacher** (`tacet.tiers.llm`, backed by `tacet.llm`). A
  pluggable `Teacher` answers queries missed by Tiers 1–2. `tacet.llm.teacher`
  defines `Teacher`, `OracleTeacher`, `CallableTeacher`, and `Narrator`;
  `tacet.llm.teachers.llm` wraps LLM APIs (`GeminiTeacher`, `GrokTeacher`,
  `FallbackChainTeacher`), `tacet.llm.teachers.compliance` supports compliance
  tasks, and `tacet.llm.metering` tracks token/cost metering.

Per-tier cost and latency model constants (`TIER_COST`, `TIER_LATENCY_MS`) and
cascade hyperparameters (`CascadeConfig`) live in `tacet.cascade.config`. An
`Answer` carries `(head, relation, tier, answers, text, confidence, cost,
latency_ms, proof, note, grounded)`.

## Online & offline distillation

`tacet.distill` transfers knowledge down the cascade so blended query cost
approaches the symbolic floor over time:

- **Online distillation loop** (`Distiller`, `mine_rules` in
  `tacet.distill.distill`):
  - **fact write-back** — stores teacher answers as graph edges so repeats hit
    Tier 1;
  - **KGE augmentation** — adds teacher triples to Tier-2 training;
  - **rule synthesis** — AMIE-style Horn rule mining (`tacet.distill.amie`) and
    compliance rule mining (`tacet.distill.compliance_miner`) promote recurring
    patterns to Tier 1 rules so queries generalise to unseen entities.
- **Offline Tier-4 student export** (`tacet.distill.export`,
  `tacet.distill.tier4_runner`): 3-arm SFT exporter (`ExportRecord` with strict
  fail-closed `EntityLeakageError` checks) and QLoRA evaluation harness.

## Supporting modules

- `tacet.core.graph` — `WorldGraph`, typed labeled-property graph with loaders.
- `tacet.core.ontology` — typed `Ontology`, axioms, induction, and checks.
- `tacet.core.symbolic` — `Rule`, `RuleEngine`, derivations, and entailment checks.
- `tacet.data` — dataset loaders (`metaqa`, `proofwriter`, `privaci`,
  `privaci_graph`, `privaci_vocab` / `privaci_vocab.json`, and `worldgeo.json`).
- `tacet.eval` — benchmark generator (`benchmark`), baselines (`baselines`),
  process-parallel experiment grid (`experiment`), auditability metrics
  (`eval_audit`), `metrics`, `rule_precision`, and `unseen` entity evaluation.
- `tacet.cli` — CLI entry point (`tacet demo`, `tacet experiment`).
