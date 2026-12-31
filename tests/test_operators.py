"""Unit tests for DataFlow-style TrajectoryFilterOperator quality gates."""

from resetforge.models import DiffReport, EvalResult, StepRecord, Trajectory
from resetforge.operators import TrajectoryFilterOperator


def _make_traj(
    traj_id: str,
    passed: bool,
    steps: list[tuple[str, dict]],
    reset_verified: bool = True,
) -> Trajectory:
    records = [
        StepRecord(
            step_index=i + 1,
            thought="step",
            tool=tool,
            arguments=args,
            observation="ok",
            success=True,
            latency_ms=1.0,
        )
        for i, (tool, args) in enumerate(steps)
    ]
    return Trajectory(
        trajectory_id=traj_id,
        task_id="demo_task",
        domain="scientific_repro",
        difficulty="medium",
        solver_name="test_solver",
        prompt="fix bug",
        steps=records,
        eval_result=EvalResult(
            task_id="demo_task",
            passed=passed,
            reward=1.0 if passed else 0.0,
            returncode=0 if passed else 1,
            stdout="PASS" if passed else "",
            stderr="" if passed else "FAIL",
            duration_ms=5.0,
            workspace_diff=DiffReport(modified=["pipeline.py"]),
            reset_verified=reset_verified,
        ),
    )


def test_trajectory_filter_operator_rejects_low_quality_rollouts() -> None:
    good = _make_traj(
        "t_good",
        passed=True,
        steps=[
            ("list_files", {"path": "."}),
            ("read_file", {"path": "pipeline.py"}),
            ("apply_patch", {"path": "pipeline.py"}),
            ("run_command", {"command": ["python3", "verify.py"]}),
        ],
    )
    failed = _make_traj(
        "t_fail",
        passed=False,
        steps=[
            ("list_files", {"path": "."}),
            ("run_command", {"command": ["python3", "verify.py"]}),
        ],
    )
    looping = _make_traj(
        "t_loop",
        passed=True,
        steps=[
            ("read_file", {"path": "pipeline.py"}),
            ("read_file", {"path": "pipeline.py"}),
            ("read_file", {"path": "pipeline.py"}),
            ("run_command", {"command": ["python3", "verify.py"]}),
        ],
    )
    unverified_reset = _make_traj(
        "t_unverified",
        passed=True,
        steps=[
            ("list_files", {"path": "."}),
            ("apply_patch", {"path": "pipeline.py"}),
            ("run_command", {"command": ["python3", "verify.py"]}),
        ],
        reset_verified=False,
    )

    op = TrajectoryFilterOperator(
        require_passed=True,
        min_steps=3,
        max_duplicate_ratio=0.35,
        require_reset_verified=True,
    )
    kept, rejected = op.run([good, failed, looping, unverified_reset])
    assert [t.trajectory_id for t in kept] == ["t_good"]
    assert rejected["failed_verifier"] == 1
    assert rejected["looping_tool_calls"] == 1
    assert rejected["reset_unverified"] == 1
