# ResetForge

**Resettable Workspace → Long-Horizon Agent Task & Verifiable Reasoning Data Synthesis Engine**  
**面向真实科研与工业工作空间的可重置 Agent 任务与长程推理数据合成引擎**

> Built for **ModelScope AI Hackathon Tour 2027 (魔搭 AI 公开赛 2027) — Track 8: Large Model Data (OpenDCAI@PKU)**.

---

## Why ResetForge?

Training and evaluating long-horizon reasoning agents requires two things that static QA datasets cannot provide:
1. **Deterministically resettable real workspaces** — where every rollout starts from an exact byte-identical directory state (scientific scripts, CSV/JSON artifacts, configs, multi-file pipelines) and is scored by an objective verifier.
2. **DataFlow-style composable operators** — turning clean research/industrial repositories into verifiable tasks, filtering out looping or low-signal rollouts, and exporting post-training datasets (**SFT**, **DPO**, **RLVR / GRPO**) and **One-Eval**-compatible benchmarks in one command.

---

## Core Architecture

```text
Clean Research / Industrial Workspace
   │
   ▼  DataFlow-Style Synthesis Operators (__init__ + run)
   │  ├── BugInjectionOperator      (controlled logic / numerical defects)
   │  ├── PipelineDriftOperator     (cross-file schema & config drift)
   │  └── ReproAuditOperator        (seed / artifact reproducibility audit)
   ▼
WorkspaceSnapshotManager (SHA-256 Content-Addressed Manifest + ~2 ms Deterministic Reset)
   │
   ▼
WorkspaceEnv (6 Sandboxed Tools + Path-Traversal Guard + PYTHONDONTWRITEBYTECODE=1)
   │  ├── ReferenceDiagnosticSolver (offline zero-cost regression & golden trajectories)
   │  ├── NaiveBaselineSolver       (contrastive negative rollouts for DPO)
   │  └── OpenAICompatibleAgent     (ModelScope / Qwen / DeepSeek / vLLM / SGLang)
   ▼
TrajectoryFilterOperator (Verifier Pass + Min Steps + Anti-Looping + Reset Fidelity)
   │
   ▼
DatasetExporter
   ├── sft_trajectories.jsonl       (OpenAI multi-turn messages format)
   ├── dpo_preferences.jsonl        (chosen vs. rejected same-task trajectory pairs)
   └── rlvr_benchmark_tasks.jsonl   (verifiable-reward task spec for GRPO / One-Eval)
```

### Engineering Highlight: Eliminating Stale `.pyc` Nondeterminism in Millisecond Sandboxes
When an agent sandbox resets and patches a Python file within the same 1-second filesystem `mtime` bucket with a same-byte-length edit (e.g., `+=` → `-=` or `<` → `>`), CPython's default timestamp+size `.pyc` cache silently executes the **stale pre-patch bytecode**, causing false verifier failures. `ResetForge` explicitly isolates every sandboxed subprocess with `PYTHONDONTWRITEBYTECODE=1` and verifies SHA-256 post-reset workspace hashes after every episode.

---

## Built-in Benchmark Suite (3 Domains × 9 Tiered Long-Horizon Tasks)

| Domain | Task ID | Difficulty | Synthesis Operator | Root Cause Type |
| :--- | :--- | :--- | :--- | :--- |
| `scientific_repro` | `sci_repro_01_seed_drift` | Easy | `ReproAuditOperator` | Canonical experiment seed drift |
| `scientific_repro` | `sci_repro_02_grad_sign` | Medium | `BugInjectionOperator` | Gradient ascent sign bug in OLS loop |
| `scientific_repro` | `sci_repro_03_norm_and_r2` | Hard | `PipelineDriftOperator` | Disabled normalization + broken R² formula |
| `industrial_etl` | `iot_etl_01_temp_comparator` | Easy | `BugInjectionOperator` | Inverted temperature alert comparator |
| `industrial_etl` | `iot_etl_02_schema_header_drift` | Medium | `PipelineDriftOperator` | Upstream CSV header rename vs. schema |
| `industrial_etl` | `iot_etl_03_multi_anomaly_and_threshold` | Hard | `PipelineDriftOperator` | `elif` masking dual faults + threshold drift |
| `billing_audit` | `billing_01_refund_filter` | Easy | `BugInjectionOperator` | Refunded order not excluded from settlement |
| `billing_audit` | `billing_02_discount_sign` | Medium | `BugInjectionOperator` | Volume discount added instead of subtracted |
| `billing_audit` | `billing_03_tax_and_threshold_drift` | Hard | `PipelineDriftOperator` | VAT rate drift + hardcoded discount threshold |

---

## Quick Start (Zero Paid Dependencies, Runs in Seconds)

```bash
# 1. Run full unit & end-to-end test suite
PYTHONPATH=. pytest -v

# 2. Run the 9-task reproducible benchmark & export SFT/DPO/RLVR JSONL datasets
PYTHONPATH=. python3 -m resetforge.cli benchmark --output-dir outputs/demo_run

# 3. (Optional) Benchmark any live OpenAI-compatible LLM (ModelScope / Qwen / DeepSeek / vLLM)
OPENAI_BASE_URL="https://api-inference.modelscope.cn/v1" \
OPENAI_API_KEY="YOUR_KEY" \
PYTHONPATH=. python3 -m resetforge.cli benchmark \
  --output-dir outputs/llm_run \
  --llm \
  --model "Qwen/Qwen2.5-Coder-32B-Instruct"
```

---

## Verified Local Results

Executed on Linux (Python 3.12, pure CPU, zero external API calls):

| Metric | Measured Result |
| :--- | :--- |
| Automated test suite (`pytest`) | **6 / 6 PASSED** |
| Workspace snapshot reset latency (median) | **~2.2 ms** |
| Post-episode SHA-256 reset fidelity | **100% (18 / 18 rollouts)** |
| Initial buggy workspace verifier failure rate | **100% (9 / 9 fail before fix)** |
| `reference_diagnostic_solver` Pass@1 | **100% (9 / 9, avg 5.67 steps)** |
| `naive_inspect_baseline` Pass@1 | **0% (0 / 9, avg 2.00 steps)** |
| Exported datasets per run | **9 SFT trajectories + 9 DPO preference pairs + 9 RLVR tasks** |

---

## Repository Layout

- `resetforge/snapshot.py` — SHA-256 content-addressed snapshotting, millisecond deterministic reset, diff audit, sandbox path guards.
- `resetforge/operators.py` — DataFlow-style `BaseOperator(__init__, run)` synthesis and trajectory quality filtering operators.
- `resetforge/env.py` — Resettable `WorkspaceEnv` with 6 sandboxed tools and deterministic verifier scoring.
- `resetforge/solver.py` — Offline diagnostic solver, contrastive baseline solver, and zero-dependency OpenAI-compatible LLM agent.
- `resetforge/exporter.py` — Multi-format JSONL exporter for SFT, DPO, and RLVR / One-Eval.
- `resetforge/workspaces.py` — 3 realistic research/industrial base workspaces + 9 tiered benchmark tasks.
- `resetforge/cli.py` — End-to-end CLI benchmark runner.
- `tests/` — Unit and end-to-end tests covering reset fidelity, sandbox security, operators, and dataset exports.
- `SUBMISSION_GUIDE.md` — Copy-paste guide for ModelScope AI Hackathon Tour 2027 registration.

## License

Apache-2.0
