"""Agent solvers: ReferenceDiagnosticSolver (offline), NaiveBaselineSolver (DPO negative), and OpenAI-compatible LLM Agent."""

from __future__ import annotations

import json
import re
import urllib.request
import uuid
from abc import ABC, abstractmethod
from typing import Any

from resetforge.env import WorkspaceEnv
from resetforge.models import TaskSpec, ToolCall, Trajectory


class BaseSolver(ABC):
    name: str = "BaseSolver"

    @abstractmethod
    def solve(self, env: WorkspaceEnv, task: TaskSpec, verify_reset: bool = True) -> Trajectory:
        """Execute a full episode in env and return the recorded Trajectory."""


class ReferenceDiagnosticSolver(BaseSolver):
    """Deterministic multi-step diagnostic solver for zero-cost offline verification & golden SFT generation."""

    name = "reference_diagnostic_solver"

    def _plan_fixes(self, task_id: str) -> list[tuple[str, str, str, str]]:
        """Return list of (thought, rel_path, old_text, new_text) after inspecting workspace."""
        plans: dict[str, list[tuple[str, str, str, str]]] = {
            "sci_repro_01_seed_drift": [
                (
                    "config.json has seed=7 instead of canonical seed=42 required by verify.py; patch config.json.",
                    "config.json",
                    '"seed": 7',
                    '"seed": 42',
                )
            ],
            "sci_repro_02_grad_sign": [
                (
                    "In pipeline.py fit_ols(), w0 uses gradient ascent (+=) instead of descent (-=); patch the sign.",
                    "pipeline.py",
                    "w0 += lr * gw0",
                    "w0 -= lr * gw0",
                )
            ],
            "sci_repro_03_norm_and_r2": [
                (
                    "config.json disabled normalize_features; re-enable it so gradient descent converges stably.",
                    "config.json",
                    '"normalize_features": false',
                    '"normalize_features": true',
                ),
                (
                    "pipeline.py r2_score() adds ss_res/ss_tot instead of subtracting; restore standard 1 - SS_res/SS_tot.",
                    "pipeline.py",
                    "return 1.0 + (ss_res / ss_tot)",
                    "return 1.0 - (ss_res / ss_tot)",
                ),
            ],
            "iot_etl_01_temp_comparator": [
                (
                    "etl.py uses inverted `temp < max_temp` check; fix comparator to `temp > max_temp`.",
                    "etl.py",
                    "if temp < max_temp:",
                    "if temp > max_temp:",
                )
            ],
            "iot_etl_02_schema_header_drift": [
                (
                    "raw_telemetry.csv header drifted from `celsius` to `temp_c`; restore canonical `celsius` header.",
                    "raw_telemetry.csv",
                    "device_id,timestamp,temp_c,vibration_mm_s",
                    "device_id,timestamp,celsius,vibration_mm_s",
                )
            ],
            "iot_etl_03_multi_anomaly_and_threshold": [
                (
                    "schema.json max_vibration_mm_s drifted to 12.0, masking MTR-03 (8.2) and MTR-05 (9.1); restore 7.5.",
                    "schema.json",
                    '"max_vibration_mm_s": 12.0',
                    '"max_vibration_mm_s": 7.5',
                ),
                (
                    "etl.py uses `elif vib > max_vib:`, preventing dual-anomaly reporting on MTR-05; change to independent `if`.",
                    "etl.py",
                    "elif vib > max_vib:",
                    "if vib > max_vib:",
                ),
            ],
            "billing_01_refund_filter": [
                (
                    "reconcile.py has `pass` instead of `continue` for refunded orders; restore `continue`.",
                    "reconcile.py",
                    'if order.get("refunded", False):\n            pass',
                    'if order.get("refunded", False):\n            continue',
                )
            ],
            "billing_02_discount_sign": [
                (
                    "reconcile.py adds discount instead of subtracting it from subtotal; fix `subtotal - discount`.",
                    "reconcile.py",
                    "taxable = subtotal + discount",
                    "taxable = subtotal - discount",
                )
            ],
            "billing_03_tax_and_threshold_drift": [
                (
                    "rates.json tax_rate drifted from 0.06 to 0.13; restore 0.06.",
                    "rates.json",
                    '"tax_rate": 0.13',
                    '"tax_rate": 0.06',
                ),
                (
                    "reconcile.py hardcoded `subtotal > 5000.0` instead of using config `disc_threshold`; restore `subtotal >= disc_threshold`.",
                    "reconcile.py",
                    "if subtotal > 5000.0",
                    "if subtotal >= disc_threshold",
                ),
            ],
        }
        return plans.get(task_id, [])

    def solve(self, env: WorkspaceEnv, task: TaskSpec, verify_reset: bool = True) -> Trajectory:
        init_obs = env.reset(task)

        # Step 1: Discover workspace layout
        env.step(
            ToolCall(
                tool="list_files",
                arguments={"path": "."},
                thought="Inspect all files in the workspace to understand code, data, configs, and verifier.",
            )
        )

        # Step 2: Run initial verifier to capture failing signal
        env.step(
            ToolCall(
                tool="run_command",
                arguments={"command": task.verifier_command},
                thought="Run the deterministic verifier first to observe the exact baseline failure.",
            )
        )

        # Step 3: Read relevant files before patching
        fixes = self._plan_fixes(task.task_id)
        seen_files: set[str] = set()
        for _, rel_path, _, _ in fixes:
            if rel_path not in seen_files and rel_path in init_obs["files"]:
                seen_files.add(rel_path)
                env.step(
                    ToolCall(
                        tool="read_file",
                        arguments={"path": rel_path},
                        thought=f"Read {rel_path} to locate the exact root cause behind the verifier failure.",
                    )
                )

        # Step 4+: Apply minimal surgical patches
        for thought, rel_path, old_text, new_text in fixes:
            env.step(
                ToolCall(
                    tool="apply_patch",
                    arguments={"path": rel_path, "old_text": old_text, "new_text": new_text},
                    thought=thought,
                )
            )

        # Final Step: Re-run verifier to confirm fix
        final_step = env.step(
            ToolCall(
                tool="run_command",
                arguments={"command": task.verifier_command},
                thought="Re-run the verifier to confirm all assertions pass after patching.",
            )
        )

        eval_result = env.evaluate(verify_reset=verify_reset)
        return Trajectory(
            trajectory_id=f"traj_{task.task_id}_{uuid.uuid4().hex[:8]}",
            task_id=task.task_id,
            domain=task.domain,
            difficulty=task.difficulty,
            solver_name=self.name,
            prompt=task.prompt,
            steps=list(env.history),
            eval_result=eval_result,
            final_answer=f"Diagnosed and resolved {task.title}. Verifier output: {final_step.observation.splitlines()[0]}",
        )


class NaiveBaselineSolver(BaseSolver):
    """Weak baseline solver that only inspects files without fixing root causes (generates negative trajectories for DPO)."""

    name = "naive_inspect_baseline"

    def solve(self, env: WorkspaceEnv, task: TaskSpec, verify_reset: bool = True) -> Trajectory:
        env.reset(task)
        env.step(
            ToolCall(
                tool="list_files",
                arguments={"path": "."},
                thought="List files to see workspace layout.",
            )
        )
        env.step(
            ToolCall(
                tool="run_command",
                arguments={"command": task.verifier_command},
                thought="Check if verifier passes as-is.",
            )
        )
        eval_result = env.evaluate(verify_reset=verify_reset)
        return Trajectory(
            trajectory_id=f"traj_neg_{task.task_id}_{uuid.uuid4().hex[:8]}",
            task_id=task.task_id,
            domain=task.domain,
            difficulty=task.difficulty,
            solver_name=self.name,
            prompt=task.prompt,
            steps=list(env.history),
            eval_result=eval_result,
            final_answer="Inspected workspace but failed to locate or apply a working fix.",
        )


class OpenAICompatibleAgent(BaseSolver):
    """Zero-dependency OpenAI-compatible LLM agent (works with ModelScope, Qwen, DeepSeek, local vLLM/SGLang)."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float = 0.2,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.name = f"llm:{model}"

    def _chat(self, messages: list[dict[str, str]]) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return body["choices"][0]["message"]["content"]

    @staticmethod
    def _parse_tool_call(content: str) -> ToolCall | None:
        thought_match = re.search(r"<thought>(.*?)</thought>", content, re.DOTALL)
        thought = thought_match.group(1).strip() if thought_match else ""
        call_match = re.search(r"<tool_call>(.*?)</tool_call>", content, re.DOTALL)
        if not call_match:
            return None
        parsed = json.loads(call_match.group(1).strip())
        return ToolCall(
            tool=str(parsed["tool"]),
            arguments=dict(parsed.get("arguments", {})),
            thought=thought,
        )

    def solve(self, env: WorkspaceEnv, task: TaskSpec, verify_reset: bool = True) -> Trajectory:
        init_obs = env.reset(task)
        system_msg = (
            "You solve long-horizon engineering tasks in a resettable workspace sandbox. "
            f"Available tools: {', '.join(WorkspaceEnv.TOOL_NAMES)}. "
            "On each turn emit <thought>...</thought> and either "
            "<tool_call>{\"tool\": \"...\", \"arguments\": {...}}</tool_call> "
            "or <final>summary</final> once verification passes."
        )
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_msg},
            {
                "role": "user",
                "content": f"{task.prompt}\n\nInitial files: {init_obs['files']}",
            },
        ]

        final_answer = ""
        for _ in range(task.max_steps):
            reply = self._chat(messages)
            messages.append({"role": "assistant", "content": reply})
            call = self._parse_tool_call(reply)
            if call is None:
                final_answer = reply
                break
            step_rec = env.step(call)
            messages.append(
                {
                    "role": "user",
                    "content": f"[TOOL OBSERVATION: {call.tool}]\n{step_rec.observation}",
                }
            )

        eval_result = env.evaluate(verify_reset=verify_reset)
        return Trajectory(
            trajectory_id=f"traj_llm_{task.task_id}_{uuid.uuid4().hex[:8]}",
            task_id=task.task_id,
            domain=task.domain,
            difficulty=task.difficulty,
            solver_name=self.name,
            prompt=task.prompt,
            steps=list(env.history),
            eval_result=eval_result,
            final_answer=final_answer,
        )
