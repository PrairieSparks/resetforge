"""Command-line interface for ResetForge: synthesize, benchmark, verify-reset, and export datasets."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

from resetforge.env import WorkspaceEnv
from resetforge.exporter import DatasetExporter
from resetforge.models import Trajectory
from resetforge.operators import TrajectoryFilterOperator
from resetforge.snapshot import WorkspaceSnapshotManager
from resetforge.solver import (
    BaseSolver,
    NaiveBaselineSolver,
    OpenAICompatibleAgent,
    ReferenceDiagnosticSolver,
)
from resetforge.workspaces import build_benchmark_suite


def run_benchmark(
    output_dir: Path,
    use_llm: bool = False,
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
) -> dict:
    """End-to-end reproducible benchmark: synthesize -> rollout -> verify -> reset check -> export."""
    output_dir = output_dir.resolve()
    store_dir = output_dir / "snapshots"
    base_ws_dir = output_dir / "base_workspaces"
    runtime_dir = output_dir / "runtime_sandbox"
    datasets_dir = output_dir / "datasets"

    snap_mgr = WorkspaceSnapshotManager(store_dir)
    tasks = build_benchmark_suite(snap_mgr, base_ws_dir)
    env = WorkspaceEnv(snap_mgr, runtime_dir)

    # Measure pure reset latency across all 9 snapshots
    reset_latencies_ms: list[float] = []
    for task in tasks:
        t0 = time.perf_counter()
        snap_mgr.reset(task.workspace_snapshot_id, runtime_dir)
        reset_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    solvers: list[BaseSolver] = [ReferenceDiagnosticSolver(), NaiveBaselineSolver()]
    if use_llm:
        resolved_url = base_url or os.environ.get("OPENAI_BASE_URL", "https://api-inference.modelscope.cn/v1")
        resolved_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        resolved_model = model or os.environ.get("RESETFORGE_MODEL", "Qwen/Qwen2.5-Coder-32B-Instruct")
        if not resolved_key:
            raise ValueError("OPENAI_API_KEY is required when --llm is enabled")
        solvers.append(OpenAICompatibleAgent(resolved_url, resolved_key, resolved_model))

    all_trajectories: list[Trajectory] = []
    per_solver_summary: dict[str, dict] = {}

    for solver in solvers:
        solver_trajs: list[Trajectory] = []
        for task in tasks:
            traj = solver.solve(env, task, verify_reset=True)
            solver_trajs.append(traj)
            all_trajectories.append(traj)

        passed_cnt = sum(1 for t in solver_trajs if t.passed)
        reset_ok_cnt = sum(1 for t in solver_trajs if t.eval_result.reset_verified)
        avg_steps = round(sum(t.num_steps for t in solver_trajs) / max(len(solver_trajs), 1), 2)
        per_solver_summary[solver.name] = {
            "total_tasks": len(solver_trajs),
            "passed": passed_cnt,
            "pass_rate": round(passed_cnt / max(len(solver_trajs), 1), 4),
            "avg_steps": avg_steps,
            "reset_verified_rate": round(reset_ok_cnt / max(len(solver_trajs), 1), 4),
            "task_results": [
                {
                    "task_id": t.task_id,
                    "domain": t.domain,
                    "difficulty": t.difficulty,
                    "passed": t.passed,
                    "steps": t.num_steps,
                    "reset_verified": t.eval_result.reset_verified,
                    "modified_files": t.eval_result.workspace_diff.modified,
                }
                for t in solver_trajs
            ],
        }

    # Filter high-quality trajectories via DataFlow-style TrajectoryFilterOperator
    flt = TrajectoryFilterOperator(require_passed=True, min_steps=3, require_reset_verified=True)
    kept_sft, rejected = flt.run(all_trajectories)

    sft_count = DatasetExporter.export_sft_jsonl(kept_sft, datasets_dir / "sft_trajectories.jsonl")
    dpo_count = DatasetExporter.export_dpo_jsonl(all_trajectories, datasets_dir / "dpo_preferences.jsonl")
    rlvr_count = DatasetExporter.export_rlvr_jsonl(tasks, datasets_dir / "rlvr_benchmark_tasks.jsonl")

    summary = {
        "num_domains": 3,
        "num_tasks": len(tasks),
        "reset_latency_ms_median": round(statistics.median(reset_latencies_ms), 3),
        "reset_latency_ms_max": round(max(reset_latencies_ms), 3),
        "solvers": per_solver_summary,
        "filter_stats": {
            "total_collected": len(all_trajectories),
            "kept_for_sft": len(kept_sft),
            "rejection_reasons": rejected,
        },
        "exported_datasets": {
            "sft_jsonl": str(datasets_dir / "sft_trajectories.jsonl"),
            "sft_records": sft_count,
            "dpo_jsonl": str(datasets_dir / "dpo_preferences.jsonl"),
            "dpo_pairs": dpo_count,
            "rlvr_jsonl": str(datasets_dir / "rlvr_benchmark_tasks.jsonl"),
            "rlvr_tasks": rlvr_count,
        },
    }
    (output_dir / "benchmark_report.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="resetforge",
        description="ResetForge: Resettable Workspace -> Long-Horizon Agent Task & Data Synthesis Toolkit",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    bench = sub.add_parser("benchmark", help="Synthesize 9 tasks, run solvers, verify resets, and export datasets")
    bench.add_argument("--output-dir", type=Path, default=Path("outputs/demo_run"))
    bench.add_argument("--llm", action="store_true", help="Also evaluate an OpenAI-compatible LLM endpoint")
    bench.add_argument("--base-url", type=str, default=None)
    bench.add_argument("--api-key", type=str, default=None)
    bench.add_argument("--model", type=str, default=None)

    args = parser.parse_args(argv)
    if args.command == "benchmark":
        summary = run_benchmark(
            output_dir=args.output_dir,
            use_llm=args.llm,
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.model,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
