"""Export filtered trajectories into SFT, DPO, GRPO/RLVR, and One-Eval compatible JSONL datasets."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from resetforge.models import TaskSpec, Trajectory

SYSTEM_PROMPT = (
    "You are an autonomous long-horizon engineering agent working inside a resettable "
    "workspace sandbox. Diagnose root causes across files, apply clean fixes, and verify "
    "results deterministically using the available workspace tools."
)


class DatasetExporter:
    """Converts trajectories and tasks into standard post-training and evaluation formats."""

    @staticmethod
    def _trajectory_to_messages(traj: Trajectory) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": traj.prompt},
        ]
        for step in traj.steps:
            assistant_turn = (
                f"<thought>\n{step.thought}\n</thought>\n"
                f"<tool_call>\n{json.dumps({'tool': step.tool, 'arguments': step.arguments}, ensure_ascii=False)}\n</tool_call>"
            )
            messages.append({"role": "assistant", "content": assistant_turn})
            messages.append(
                {
                    "role": "tool",
                    "name": step.tool,
                    "content": step.observation,
                }
            )
        final_msg = traj.final_answer or (
            f"Completed task {traj.task_id} in {traj.num_steps} steps. "
            f"Verifier passed={traj.passed}."
        )
        messages.append({"role": "assistant", "content": final_msg})
        return messages

    @classmethod
    def export_sft_jsonl(cls, trajectories: list[Trajectory], output_path: str | Path) -> int:
        """Export OpenAI/DataFlow-compatible multi-turn SFT messages JSONL."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        with out.open("w", encoding="utf-8") as f:
            for traj in trajectories:
                if not traj.passed:
                    continue
                record = {
                    "id": traj.trajectory_id,
                    "task_id": traj.task_id,
                    "domain": traj.domain,
                    "difficulty": traj.difficulty,
                    "num_steps": traj.num_steps,
                    "reward": traj.reward,
                    "messages": cls._trajectory_to_messages(traj),
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
        return count

    @classmethod
    def export_dpo_jsonl(cls, trajectories: list[Trajectory], output_path: str | Path) -> int:
        """Pair passing (chosen) and failing (rejected) trajectories on the same task for DPO training."""
        by_task: dict[str, dict[str, list[Trajectory]]] = defaultdict(lambda: {"pos": [], "neg": []})
        for traj in trajectories:
            bucket = "pos" if traj.passed else "neg"
            by_task[traj.task_id][bucket].append(traj)

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        with out.open("w", encoding="utf-8") as f:
            for task_id, buckets in sorted(by_task.items()):
                for pos in buckets["pos"]:
                    for neg in buckets["neg"]:
                        record = {
                            "task_id": task_id,
                            "domain": pos.domain,
                            "difficulty": pos.difficulty,
                            "prompt": [
                                {"role": "system", "content": SYSTEM_PROMPT},
                                {"role": "user", "content": pos.prompt},
                            ],
                            "chosen": cls._trajectory_to_messages(pos)[2:],
                            "rejected": cls._trajectory_to_messages(neg)[2:],
                            "chosen_reward": pos.reward,
                            "rejected_reward": neg.reward,
                        }
                        f.write(json.dumps(record, ensure_ascii=False) + "\n")
                        count += 1
        return count

    @classmethod
    def export_rlvr_jsonl(cls, tasks: list[TaskSpec], output_path: str | Path) -> int:
        """Export RLVR / GRPO & One-Eval compatible verifiable-reward task benchmark JSONL."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            for task in tasks:
                record = {
                    "task_id": task.task_id,
                    "domain": task.domain,
                    "difficulty": task.difficulty,
                    "title": task.title,
                    "prompt": task.prompt,
                    "workspace_snapshot_id": task.workspace_snapshot_id,
                    "verifier_command": task.verifier_command,
                    "expected_min_steps": task.expected_min_steps,
                    "max_steps": task.max_steps,
                    "tags": task.tags,
                    "reward_type": "verifiable_exit_code",
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return len(tasks)
