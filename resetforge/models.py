"""Core data structures for ResetForge tasks, snapshots, trajectories, and evaluations."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class WorkspaceManifest:
    """Deterministic SHA-256 manifest describing every file inside a workspace snapshot."""

    snapshot_id: str
    root_hash: str
    file_hashes: dict[str, str]
    total_bytes: int
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorkspaceManifest":
        return cls(**data)


@dataclass
class DiffReport:
    """File-level difference between two workspace states."""

    added: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    modified: list[str] = field(default_factory=list)

    @property
    def is_clean(self) -> bool:
        return not (self.added or self.removed or self.modified)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TaskSpec:
    """Specification for a resettable long-horizon agent task."""

    task_id: str
    domain: str
    difficulty: str  # easy | medium | hard
    title: str
    prompt: str
    workspace_snapshot_id: str
    verifier_command: list[str]
    expected_min_steps: int = 3
    max_steps: int = 16
    timeout_seconds: int = 15
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TaskSpec":
        return cls(**data)


@dataclass
class ToolCall:
    """Structured tool invocation emitted by an agent."""

    tool: str
    arguments: dict[str, Any] = field(default_factory=dict)
    thought: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StepRecord:
    """Single environment interaction turn."""

    step_index: int
    thought: str
    tool: str
    arguments: dict[str, Any]
    observation: str
    success: bool
    latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvalResult:
    """Deterministic verifier evaluation outcome for a task rollout."""

    task_id: str
    passed: bool
    reward: float
    returncode: int
    stdout: str
    stderr: str
    duration_ms: float
    workspace_diff: DiffReport
    reset_verified: bool = False

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["workspace_diff"] = self.workspace_diff.to_dict()
        return payload


@dataclass
class Trajectory:
    """Complete multi-step agent reasoning trajectory with verifiable reward."""

    trajectory_id: str
    task_id: str
    domain: str
    difficulty: str
    solver_name: str
    prompt: str
    steps: list[StepRecord]
    eval_result: EvalResult
    final_answer: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def num_steps(self) -> int:
        return len(self.steps)

    @property
    def passed(self) -> bool:
        return self.eval_result.passed

    @property
    def reward(self) -> float:
        return self.eval_result.reward

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["eval_result"] = self.eval_result.to_dict()
        return payload
