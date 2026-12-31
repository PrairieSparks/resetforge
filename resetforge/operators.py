"""DataFlow-style operators (__init__ + run) for synthesizing resettable tasks and filtering trajectories."""

from __future__ import annotations

import shutil
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from resetforge.models import TaskSpec, Trajectory
from resetforge.snapshot import WorkspaceSnapshotManager, safe_resolve


class BaseOperator(ABC):
    """Unified DataFlow-style operator abstraction: configure in __init__, execute in run()."""

    name: str = "BaseOperator"

    @abstractmethod
    def run(self, *args: Any, **kwargs: Any) -> Any:
        """Execute operator logic and return structured output."""


class BugInjectionOperator(BaseOperator):
    """Transforms a clean research/industrial workspace into a resettable bug-fix task via controlled mutations."""

    name = "BugInjectionOperator"

    def __init__(
        self,
        snapshot_manager: WorkspaceSnapshotManager,
        mutations: list[tuple[str, str, str]],
        verifier_command: list[str],
        domain: str = "engineering",
        difficulty: str = "medium",
        expected_min_steps: int = 4,
        max_steps: int = 16,
        tags: list[str] | None = None,
    ) -> None:
        """
        Args:
            snapshot_manager: Snapshot store where the faulty workspace will be captured.
            mutations: List of (relative_file_path, original_substring, mutated_substring).
            verifier_command: Deterministic shell command executed inside workspace to score completion.
        """
        self.snapshot_manager = snapshot_manager
        self.mutations = mutations
        self.verifier_command = verifier_command
        self.domain = domain
        self.difficulty = difficulty
        self.expected_min_steps = expected_min_steps
        self.max_steps = max_steps
        self.tags = tags or ["bug-fix", "long-horizon"]

    def run(
        self,
        base_workspace: str | Path,
        task_id: str,
        title: str,
        prompt: str,
        metadata: dict[str, Any] | None = None,
    ) -> TaskSpec:
        base_path = Path(base_workspace).resolve()
        if not base_path.is_dir():
            raise FileNotFoundError(f"Base workspace not found: {base_path}")

        with tempfile.TemporaryDirectory(prefix="rf_bug_") as tmp:
            staged = Path(tmp) / "workspace"
            shutil.copytree(base_path, staged)

            applied: list[dict[str, str]] = []
            for rel_path, target_text, replacement_text in self.mutations:
                fpath = safe_resolve(staged, rel_path)
                content = fpath.read_text(encoding="utf-8")
                if target_text not in content:
                    raise ValueError(
                        f"Mutation target not found in {rel_path}: {target_text!r}"
                    )
                updated = content.replace(target_text, replacement_text, 1)
                fpath.write_text(updated, encoding="utf-8")
                applied.append(
                    {"file": rel_path, "from": target_text, "to": replacement_text}
                )

            manifest = self.snapshot_manager.capture(staged, snapshot_id=f"{task_id}_init")

        meta = dict(metadata or {})
        meta.update(
            {
                "operator": self.name,
                "injected_mutations": applied,
                "snapshot_root_hash": manifest.root_hash,
            }
        )
        return TaskSpec(
            task_id=task_id,
            domain=self.domain,
            difficulty=self.difficulty,
            title=title,
            prompt=prompt,
            workspace_snapshot_id=manifest.snapshot_id,
            verifier_command=self.verifier_command,
            expected_min_steps=self.expected_min_steps,
            max_steps=self.max_steps,
            tags=list(self.tags),
            metadata=meta,
        )


class PipelineDriftOperator(BaseOperator):
    """Injects cross-file schema, config, or artifact drift into a multi-file data/ETL workspace."""

    name = "PipelineDriftOperator"

    def __init__(
        self,
        snapshot_manager: WorkspaceSnapshotManager,
        file_patches: list[tuple[str, str, str]],
        remove_files: list[str] | None = None,
        verifier_command: list[str] | None = None,
        domain: str = "industrial_etl",
        difficulty: str = "hard",
        expected_min_steps: int = 5,
        max_steps: int = 18,
        tags: list[str] | None = None,
    ) -> None:
        self.snapshot_manager = snapshot_manager
        self.file_patches = file_patches
        self.remove_files = remove_files or []
        self.verifier_command = verifier_command or ["python3", "verify.py"]
        self.domain = domain
        self.difficulty = difficulty
        self.expected_min_steps = expected_min_steps
        self.max_steps = max_steps
        self.tags = tags or ["cross-file", "pipeline-drift", "long-horizon"]

    def run(
        self,
        base_workspace: str | Path,
        task_id: str,
        title: str,
        prompt: str,
        metadata: dict[str, Any] | None = None,
    ) -> TaskSpec:
        base_path = Path(base_workspace).resolve()
        with tempfile.TemporaryDirectory(prefix="rf_drift_") as tmp:
            staged = Path(tmp) / "workspace"
            shutil.copytree(base_path, staged)

            for rel_path, old_str, new_str in self.file_patches:
                fpath = safe_resolve(staged, rel_path)
                content = fpath.read_text(encoding="utf-8")
                if old_str not in content:
                    raise ValueError(f"Drift patch target not found in {rel_path}: {old_str!r}")
                fpath.write_text(content.replace(old_str, new_str, 1), encoding="utf-8")

            for rel_remove in self.remove_files:
                rpath = safe_resolve(staged, rel_remove)
                if rpath.exists():
                    rpath.unlink()

            manifest = self.snapshot_manager.capture(staged, snapshot_id=f"{task_id}_init")

        meta = dict(metadata or {})
        meta.update(
            {
                "operator": self.name,
                "patched_files": [p[0] for p in self.file_patches],
                "removed_files": list(self.remove_files),
                "snapshot_root_hash": manifest.root_hash,
            }
        )
        return TaskSpec(
            task_id=task_id,
            domain=self.domain,
            difficulty=self.difficulty,
            title=title,
            prompt=prompt,
            workspace_snapshot_id=manifest.snapshot_id,
            verifier_command=self.verifier_command,
            expected_min_steps=self.expected_min_steps,
            max_steps=self.max_steps,
            tags=list(self.tags),
            metadata=meta,
        )


class ReproAuditOperator(BaseOperator):
    """Creates scientific reproducibility audit tasks (config mismatch, missing report, seed drift)."""

    name = "ReproAuditOperator"

    def __init__(
        self,
        snapshot_manager: WorkspaceSnapshotManager,
        corrupt_files: dict[str, str],
        remove_files: list[str] | None = None,
        verifier_command: list[str] | None = None,
        domain: str = "scientific_repro",
        difficulty: str = "medium",
        expected_min_steps: int = 4,
        max_steps: int = 16,
        tags: list[str] | None = None,
    ) -> None:
        self.snapshot_manager = snapshot_manager
        self.corrupt_files = corrupt_files
        self.remove_files = remove_files or []
        self.verifier_command = verifier_command or ["python3", "verify.py"]
        self.domain = domain
        self.difficulty = difficulty
        self.expected_min_steps = expected_min_steps
        self.max_steps = max_steps
        self.tags = tags or ["scientific-repro", "audit", "long-horizon"]

    def run(
        self,
        base_workspace: str | Path,
        task_id: str,
        title: str,
        prompt: str,
        metadata: dict[str, Any] | None = None,
    ) -> TaskSpec:
        base_path = Path(base_workspace).resolve()
        with tempfile.TemporaryDirectory(prefix="rf_repro_") as tmp:
            staged = Path(tmp) / "workspace"
            shutil.copytree(base_path, staged)

            for rel_path, new_content in self.corrupt_files.items():
                fpath = safe_resolve(staged, rel_path)
                fpath.parent.mkdir(parents=True, exist_ok=True)
                fpath.write_text(new_content, encoding="utf-8")

            for rel_remove in self.remove_files:
                rpath = safe_resolve(staged, rel_remove)
                if rpath.exists():
                    rpath.unlink()

            manifest = self.snapshot_manager.capture(staged, snapshot_id=f"{task_id}_init")

        meta = dict(metadata or {})
        meta.update(
            {
                "operator": self.name,
                "corrupted_files": sorted(self.corrupt_files.keys()),
                "removed_files": list(self.remove_files),
                "snapshot_root_hash": manifest.root_hash,
            }
        )
        return TaskSpec(
            task_id=task_id,
            domain=self.domain,
            difficulty=self.difficulty,
            title=title,
            prompt=prompt,
            workspace_snapshot_id=manifest.snapshot_id,
            verifier_command=self.verifier_command,
            expected_min_steps=self.expected_min_steps,
            max_steps=self.max_steps,
            tags=list(self.tags),
            metadata=meta,
        )


class TrajectoryFilterOperator(BaseOperator):
    """Filters collected agent trajectories into high-signal training data (verifiable, non-degenerate, non-looping)."""

    name = "TrajectoryFilterOperator"

    def __init__(
        self,
        require_passed: bool = True,
        min_steps: int = 2,
        max_steps: int = 24,
        max_duplicate_ratio: float = 0.35,
        require_reset_verified: bool = True,
    ) -> None:
        self.require_passed = require_passed
        self.min_steps = min_steps
        self.max_steps = max_steps
        self.max_duplicate_ratio = max_duplicate_ratio
        self.require_reset_verified = require_reset_verified

    @staticmethod
    def _duplicate_call_ratio(traj: Trajectory) -> float:
        if not traj.steps:
            return 1.0
        signatures = [
            f"{s.tool}:{sorted(s.arguments.items())}" for s in traj.steps
        ]
        unique = len(set(signatures))
        return 1.0 - (unique / len(signatures))

    def run(self, trajectories: list[Trajectory]) -> tuple[list[Trajectory], dict[str, int]]:
        kept: list[Trajectory] = []
        rejection_reasons: dict[str, int] = {
            "failed_verifier": 0,
            "too_short": 0,
            "too_long": 0,
            "looping_tool_calls": 0,
            "reset_unverified": 0,
        }

        for traj in trajectories:
            if self.require_passed and not traj.passed:
                rejection_reasons["failed_verifier"] += 1
                continue
            if traj.num_steps < self.min_steps:
                rejection_reasons["too_short"] += 1
                continue
            if traj.num_steps > self.max_steps:
                rejection_reasons["too_long"] += 1
                continue
            if self._duplicate_call_ratio(traj) > self.max_duplicate_ratio:
                rejection_reasons["looping_tool_calls"] += 1
                continue
            if self.require_reset_verified and not traj.eval_result.reset_verified:
                rejection_reasons["reset_unverified"] += 1
                continue
            kept.append(traj)

        return kept, rejection_reasons
