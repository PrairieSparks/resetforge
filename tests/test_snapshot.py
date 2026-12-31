"""Unit tests for WorkspaceSnapshotManager, SHA-256 integrity, and sandbox path guards."""

from pathlib import Path
import pytest

from resetforge.snapshot import WorkspaceSnapshotManager, safe_resolve


def test_capture_modify_diff_and_deterministic_reset(tmp_path: Path) -> None:
    src = tmp_path / "src_ws"
    src.mkdir()
    (src / "a.txt").write_text("hello", encoding="utf-8")
    (src / "sub").mkdir()
    (src / "sub" / "b.txt").write_text("world", encoding="utf-8")

    mgr = WorkspaceSnapshotManager(tmp_path / "snapshots")
    manifest = mgr.capture(src, snapshot_id="demo_v1")
    assert manifest.snapshot_id == "demo_v1"
    assert sorted(manifest.file_hashes.keys()) == ["a.txt", "sub/b.txt"]

    runtime = tmp_path / "runtime"
    restored = mgr.reset("demo_v1", runtime)
    assert restored.root_hash == manifest.root_hash
    assert mgr.diff_against_snapshot("demo_v1", runtime).is_clean

    # Mutate, add, and delete files in runtime
    (runtime / "a.txt").write_text("mutated", encoding="utf-8")
    (runtime / "extra.log").write_text("noise", encoding="utf-8")
    (runtime / "sub" / "b.txt").unlink()

    diff = mgr.diff_against_snapshot("demo_v1", runtime)
    assert diff.modified == ["a.txt"]
    assert diff.added == ["extra.log"]
    assert diff.removed == ["sub/b.txt"]

    # Deterministic reset must wipe all drift back to identical SHA-256 root hash
    restored2 = mgr.reset("demo_v1", runtime)
    assert restored2.root_hash == manifest.root_hash
    assert not (runtime / "extra.log").exists()
    assert (runtime / "a.txt").read_text(encoding="utf-8") == "hello"
    assert (runtime / "sub" / "b.txt").read_text(encoding="utf-8") == "world"
    assert mgr.diff_against_snapshot("demo_v1", runtime).is_clean


def test_safe_resolve_blocks_path_traversal(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    inside = safe_resolve(ws, "nested/file.py")
    assert str(inside).startswith(str(ws.resolve()))

    with pytest.raises(PermissionError):
        safe_resolve(ws, "../outside.txt")
    with pytest.raises(PermissionError):
        safe_resolve(ws, "/etc/passwd")
