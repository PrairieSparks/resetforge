"""End-to-end tests for synthesized tasks, WorkspaceEnv sandbox security, and SFT/DPO/RLVR dataset export."""

import json
from pathlib import Path
import pytest

from resetforge.cli import run_benchmark
from resetforge.env import WorkspaceEnv
from resetforge.models import ToolCall
from resetforge.snapshot import WorkspaceSnapshotManager
from resetforge.workspaces import build_benchmark_suite


def test_all_synthesized_tasks_fail_before_fixing(tmp_path: Path) -> None:
    mgr = WorkspaceSnapshotManager(tmp_path / "snapshots")
    tasks = build_benchmark_suite(mgr, tmp_path / "base")
    assert len(tasks) == 9

    env = WorkspaceEnv(mgr, tmp_path / "runtime")
    for task in tasks:
        env.reset(task)
        res = env.evaluate(verify_reset=True)
        assert not res.passed, f"Initial buggy snapshot for {task.task_id} should fail verifier"
        assert res.reset_verified is True


def test_workspace_env_security_guards(tmp_path: Path) -> None:
    mgr = WorkspaceSnapshotManager(tmp_path / "snapshots")
    tasks = build_benchmark_suite(mgr, tmp_path / "base")
    env = WorkspaceEnv(mgr, tmp_path / "runtime")
    env.reset(tasks[0])

    # Path escape must fail cleanly without crashing the environment
    rec_escape = env.step(ToolCall(tool="read_file", arguments={"path": "../../etc/passwd"}))
    assert not rec_escape.success
    assert "PermissionError" in rec_escape.observation

    # Disallowed shell executable must be rejected
    rec_cmd = env.step(ToolCall(tool="run_command", arguments={"command": ["rm", "-rf", "/"]}))
    assert not rec_cmd.success
    assert "PermissionError" in rec_cmd.observation


def test_full_benchmark_and_dataset_exports(tmp_path: Path) -> None:
    out_dir = tmp_path / "bench_out"
    summary = run_benchmark(out_dir)

    assert summary["num_domains"] == 3
    assert summary["num_tasks"] == 9
    assert summary["solvers"]["reference_diagnostic_solver"]["pass_rate"] == 1.0
    assert summary["solvers"]["reference_diagnostic_solver"]["reset_verified_rate"] == 1.0
    assert summary["solvers"]["naive_inspect_baseline"]["pass_rate"] == 0.0
    assert summary["solvers"]["naive_inspect_baseline"]["reset_verified_rate"] == 1.0

    # Validate exported JSONL files
    sft_lines = Path(summary["exported_datasets"]["sft_jsonl"]).read_text(encoding="utf-8").strip().splitlines()
    dpo_lines = Path(summary["exported_datasets"]["dpo_jsonl"]).read_text(encoding="utf-8").strip().splitlines()
    rlvr_lines = Path(summary["exported_datasets"]["rlvr_jsonl"]).read_text(encoding="utf-8").strip().splitlines()

    assert len(sft_lines) == 9
    assert len(dpo_lines) == 9
    assert len(rlvr_lines) == 9

    sample_sft = json.loads(sft_lines[0])
    assert sample_sft["reward"] == 1.0
    assert len(sample_sft["messages"]) >= 8

    sample_dpo = json.loads(dpo_lines[0])
    assert sample_dpo["chosen_reward"] == 1.0
    assert sample_dpo["rejected_reward"] == 0.0
    assert len(sample_dpo["chosen"]) > len(sample_dpo["rejected"])

    sample_rlvr = json.loads(rlvr_lines[0])
    assert sample_rlvr["reward_type"] == "verifiable_exit_code"
