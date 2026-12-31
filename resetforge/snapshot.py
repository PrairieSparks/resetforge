"""Content-addressed workspace snapshotting, deterministic reset, and sandbox path guards."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

from resetforge.models import DiffReport, WorkspaceManifest

IGNORED_DIRS = {"__pycache__", ".git", ".pytest_cache", ".resetforge_meta"}
IGNORED_SUFFIXES = {".pyc", ".pyo"}


def safe_resolve(workspace_root: Path, rel_path: str) -> Path:
    """Resolve a relative path strictly inside workspace_root to prevent path traversal."""
    root = workspace_root.resolve()
    candidate = (root / rel_path).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise PermissionError(f"Path escapes workspace sandbox: {rel_path!r}") from exc
    return candidate


def _hash_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_workspace_hashes(directory: Path) -> tuple[dict[str, str], int, str]:
    """Compute sorted relative-path SHA-256 hashes, total bytes, and combined root hash."""
    root = directory.resolve()
    file_hashes: dict[str, str] = {}
    total_bytes = 0

    for current_root, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS)
        for fname in sorted(files):
            if any(fname.endswith(sfx) for sfx in IGNORED_SUFFIXES):
                continue
            fpath = Path(current_root) / fname
            if fpath.is_symlink():
                continue
            rel = fpath.relative_to(root).as_posix()
            file_hashes[rel] = _hash_file(fpath)
            total_bytes += fpath.stat().st_size

    root_hasher = hashlib.sha256()
    for rel, digest in sorted(file_hashes.items()):
        root_hasher.update(f"{rel}:{digest}\n".encode("utf-8"))
    return file_hashes, total_bytes, root_hasher.hexdigest()


def diff_hash_maps(before: dict[str, str], after: dict[str, str]) -> DiffReport:
    """Compare two workspace hash maps and produce an exact DiffReport."""
    before_keys = set(before.keys())
    after_keys = set(after.keys())
    added = sorted(after_keys - before_keys)
    removed = sorted(before_keys - after_keys)
    modified = sorted(k for k in (before_keys & after_keys) if before[k] != after[k])
    return DiffReport(added=added, removed=removed, modified=modified)


class WorkspaceSnapshotManager:
    """Manages immutable workspace snapshots and deterministic millisecond resets."""

    def __init__(self, store_dir: str | Path) -> None:
        self.store_dir = Path(store_dir).resolve()
        self.store_dir.mkdir(parents=True, exist_ok=True)

    def _snapshot_dir(self, snapshot_id: str) -> Path:
        return self.store_dir / snapshot_id

    def capture(self, source_dir: str | Path, snapshot_id: str | None = None) -> WorkspaceManifest:
        """Capture an immutable snapshot of source_dir with SHA-256 verification."""
        src = Path(source_dir).resolve()
        if not src.is_dir():
            raise FileNotFoundError(f"Workspace directory not found: {src}")

        file_hashes, total_bytes, root_hash = compute_workspace_hashes(src)
        sid = snapshot_id or f"snap_{root_hash[:12]}"
        snap_root = self._snapshot_dir(sid)
        files_dir = snap_root / "files"

        if snap_root.exists():
            shutil.rmtree(snap_root)
        files_dir.mkdir(parents=True, exist_ok=True)

        for rel in file_hashes:
            src_file = src / rel
            dst_file = files_dir / rel
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, dst_file)

        manifest = WorkspaceManifest(
            snapshot_id=sid,
            root_hash=root_hash,
            file_hashes=file_hashes,
            total_bytes=total_bytes,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        (snap_root / "manifest.json").write_text(
            json.dumps(manifest.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return manifest

    def load_manifest(self, snapshot_id: str) -> WorkspaceManifest:
        manifest_path = self._snapshot_dir(snapshot_id) / "manifest.json"
        if not manifest_path.exists():
            raise KeyError(f"Snapshot not found: {snapshot_id}")
        return WorkspaceManifest.from_dict(json.loads(manifest_path.read_text(encoding="utf-8")))

    def list_snapshots(self) -> list[WorkspaceManifest]:
        manifests: list[WorkspaceManifest] = []
        for entry in sorted(self.store_dir.iterdir()):
            mpath = entry / "manifest.json"
            if entry.is_dir() and mpath.exists():
                manifests.append(WorkspaceManifest.from_dict(json.loads(mpath.read_text(encoding="utf-8"))))
        return manifests

    def reset(self, snapshot_id: str, target_dir: str | Path) -> WorkspaceManifest:
        """Deterministically restore target_dir to the exact byte state of snapshot_id."""
        manifest = self.load_manifest(snapshot_id)
        files_dir = self._snapshot_dir(snapshot_id) / "files"
        dst = Path(target_dir).resolve()

        if dst.exists():
            shutil.rmtree(dst)
        dst.mkdir(parents=True, exist_ok=True)

        for rel in manifest.file_hashes:
            src_file = files_dir / rel
            dst_file = dst / rel
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, dst_file)

        restored_hashes, _, restored_root_hash = compute_workspace_hashes(dst)
        if restored_root_hash != manifest.root_hash or restored_hashes != manifest.file_hashes:
            raise RuntimeError(
                f"Reset integrity check failed for {snapshot_id}: "
                f"expected {manifest.root_hash}, got {restored_root_hash}"
            )
        return manifest

    def diff_against_snapshot(self, snapshot_id: str, target_dir: str | Path) -> DiffReport:
        """Compute exact file-level diff of target_dir compared to its base snapshot."""
        manifest = self.load_manifest(snapshot_id)
        current_hashes, _, _ = compute_workspace_hashes(Path(target_dir))
        return diff_hash_maps(manifest.file_hashes, current_hashes)
