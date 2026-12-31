"""Resettable agent execution environment with sandboxed workspace tools and deterministic verifier."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Any

from resetforge.models import EvalResult, StepRecord, TaskSpec, ToolCall, WorkspaceManifest
from resetforge.snapshot import WorkspaceSnapshotManager, safe_resolve

MAX_OBSERVATION_CHARS = 4000


class WorkspaceEnv:
    """Gym-like resettable environment wrapping a real file-system workspace."""

    TOOL_NAMES = (
        "list_files",
        "read_file",
        "search_text",
        "write_file",
        "apply_patch",
        "run_command",
    )

    def __init__(
        self,
        snapshot_manager: WorkspaceSnapshotManager,
        workdir: str | Path,
        allowed_cmd_prefixes: tuple[str, ...] = ("python3", "python", "pytest"),
    ) -> None:
        self.snapshot_manager = snapshot_manager
        self.workdir = Path(workdir).resolve()
        self.allowed_cmd_prefixes = allowed_cmd_prefixes
        self.current_task: TaskSpec | None = None
        self.initial_manifest: WorkspaceManifest | None = None
        self.step_count: int = 0
        self.history: list[StepRecord] = []

    def reset(self, task: TaskSpec) -> dict[str, Any]:
        """Reset workdir to the exact initial byte-state of task.workspace_snapshot_id."""
        self.current_task = task
        self.initial_manifest = self.snapshot_manager.reset(
            task.workspace_snapshot_id, self.workdir
        )
        self.step_count = 0
        self.history = []
        return {
            "task_id": task.task_id,
            "domain": task.domain,
            "difficulty": task.difficulty,
            "title": task.title,
            "prompt": task.prompt,
            "files": sorted(self.initial_manifest.file_hashes.keys()),
            "root_hash": self.initial_manifest.root_hash,
            "max_steps": task.max_steps,
        }

    def _truncate(self, text: str) -> str:
        if len(text) <= MAX_OBSERVATION_CHARS:
            return text
        return text[:MAX_OBSERVATION_CHARS] + f"\n...[truncated {len(text) - MAX_OBSERVATION_CHARS} chars]"

    def step(self, call: ToolCall) -> StepRecord:
        """Execute a single sandboxed tool call and record structured telemetry."""
        if self.current_task is None:
            raise RuntimeError("Environment must be reset() before calling step().")
        if self.step_count >= self.current_task.max_steps:
            raise RuntimeError(
                f"Step budget exhausted ({self.current_task.max_steps}) for {self.current_task.task_id}"
            )

        self.step_count += 1
        t0 = time.perf_counter()
        success = True
        try:
            obs = self._dispatch_tool(call.tool, call.arguments)
        except Exception as exc:  # noqa: BLE001
            success = False
            obs = f"ERROR ({type(exc).__name__}): {exc}"
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        record = StepRecord(
            step_index=self.step_count,
            thought=call.thought,
            tool=call.tool,
            arguments=dict(call.arguments),
            observation=self._truncate(obs),
            success=success,
            latency_ms=latency_ms,
        )
        self.history.append(record)
        return record

    def _dispatch_tool(self, tool: str, args: dict[str, Any]) -> str:
        if tool == "list_files":
            subdir = args.get("path", ".")
            base = safe_resolve(self.workdir, subdir)
            if not base.is_dir():
                raise NotADirectoryError(f"Not a directory: {subdir}")
            rels: list[str] = []
            for cur, dirs, files in os.walk(base):
                dirs[:] = sorted(d for d in dirs if d not in {"__pycache__", ".git", ".pytest_cache"})
                for fname in sorted(files):
                    fpath = Path(cur) / fname
                    rels.append(fpath.relative_to(self.workdir).as_posix())
            return "\n".join(rels) if rels else "(empty)"

        if tool == "read_file":
            rel = args["path"]
            fpath = safe_resolve(self.workdir, rel)
            if not fpath.is_file():
                raise FileNotFoundError(f"File not found: {rel}")
            lines = fpath.read_text(encoding="utf-8").splitlines()
            start = max(1, int(args.get("start_line", 1)))
            end = min(len(lines), int(args.get("end_line", len(lines))))
            numbered = [f"{i}: {lines[i - 1]}" for i in range(start, end + 1)]
            return "\n".join(numbered)

        if tool == "search_text":
            query = str(args["query"])
            matches: list[str] = []
            for cur, dirs, files in os.walk(self.workdir):
                dirs[:] = sorted(d for d in dirs if d not in {"__pycache__", ".git", ".pytest_cache"})
                for fname in sorted(files):
                    fpath = Path(cur) / fname
                    try:
                        text = fpath.read_text(encoding="utf-8")
                    except UnicodeDecodeError:
                        continue
                    rel = fpath.relative_to(self.workdir).as_posix()
                    for idx, line in enumerate(text.splitlines(), start=1):
                        if query in line:
                            matches.append(f"{rel}:{idx}: {line.strip()}")
            return "\n".join(matches) if matches else f"No matches for {query!r}"

        if tool == "write_file":
            rel = args["path"]
            content = str(args["content"])
            fpath = safe_resolve(self.workdir, rel)
            fpath.parent.mkdir(parents=True, exist_ok=True)
            fpath.write_text(content, encoding="utf-8")
            return f"Wrote {len(content)} bytes to {rel}"

        if tool == "apply_patch":
            rel = args["path"]
            old_text = str(args["old_text"])
            new_text = str(args["new_text"])
            fpath = safe_resolve(self.workdir, rel)
            if not fpath.is_file():
                raise FileNotFoundError(f"File not found: {rel}")
            content = fpath.read_text(encoding="utf-8")
            count = content.count(old_text)
            if count == 0:
                raise ValueError(f"old_text not found in {rel}")
            if count > 1 and not args.get("allow_multiple", False):
                raise ValueError(f"old_text matched {count} times in {rel}; specify a more unique snippet")
            updated = content.replace(old_text, new_text, -1 if args.get("allow_multiple") else 1)
            fpath.write_text(updated, encoding="utf-8")
            return f"Patched {rel} successfully"

        if tool == "run_command":
            cmd = args["command"]
            if isinstance(cmd, str):
                cmd_list = cmd.split()
            elif isinstance(cmd, list) and all(isinstance(x, str) for x in cmd):
                cmd_list = cmd
            else:
                raise ValueError("command must be a list of strings or whitespace-separated string")
            if not cmd_list or cmd_list[0] not in self.allowed_cmd_prefixes:
                raise PermissionError(
                    f"Command executable {cmd_list[0] if cmd_list else None!r} not in allowed list {self.allowed_cmd_prefixes}"
                )
            sub_env = dict(os.environ)
            sub_env["PYTHONDONTWRITEBYTECODE"] = "1"
            proc = subprocess.run(
                cmd_list,
                cwd=self.workdir,
                env=sub_env,
                capture_output=True,
                text=True,
                timeout=self.current_task.timeout_seconds if self.current_task else 15,
                check=False,
            )
            output = f"returncode={proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            return output.strip()

        raise ValueError(f"Unknown tool: {tool!r}. Available: {self.TOOL_NAMES}")

    def evaluate(self, verify_reset: bool = True) -> EvalResult:
        """Run the task's deterministic verifier and optionally verify clean snapshot reset."""
        if self.current_task is None or self.initial_manifest is None:
            raise RuntimeError("Environment must be reset() before evaluate().")

        diff = self.snapshot_manager.diff_against_snapshot(
            self.current_task.workspace_snapshot_id, self.workdir
        )

        t0 = time.perf_counter()
        sub_env = dict(os.environ)
        sub_env["PYTHONDONTWRITEBYTECODE"] = "1"
        try:
            proc = subprocess.run(
                self.current_task.verifier_command,
                cwd=self.workdir,
                env=sub_env,
                capture_output=True,
                text=True,
                timeout=self.current_task.timeout_seconds,
                check=False,
            )
            returncode = proc.returncode
            stdout = proc.stdout
            stderr = proc.stderr
        except subprocess.TimeoutExpired as exc:
            returncode = 124
            stdout = str(exc.stdout or "")
            stderr = f"Verifier timed out after {self.current_task.timeout_seconds}s"
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        passed = returncode == 0
        reward = 1.0 if passed else 0.0

        reset_verified = False
        if verify_reset:
            restored = self.snapshot_manager.reset(
                self.current_task.workspace_snapshot_id, self.workdir
            )
            post_diff = self.snapshot_manager.diff_against_snapshot(
                self.current_task.workspace_snapshot_id, self.workdir
            )
            reset_verified = (
                restored.root_hash == self.initial_manifest.root_hash and post_diff.is_clean
            )

        return EvalResult(
            task_id=self.current_task.task_id,
            passed=passed,
            reward=reward,
            returncode=returncode,
            stdout=self._truncate(stdout),
            stderr=self._truncate(stderr),
            duration_ms=duration_ms,
            workspace_diff=diff,
            reset_verified=reset_verified,
        )
