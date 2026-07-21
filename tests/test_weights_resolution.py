import pytest

from triplicate.workloads.boltz import resolve_weights


def test_finds_the_single_checkpoint(tmp_path):
    ckpt = tmp_path / "boltz2.ckpt"
    ckpt.write_bytes(b"w")
    assert resolve_weights(tmp_path) == ckpt


def test_searches_subdirectories(tmp_path):
    nested = tmp_path / "v2" / "boltz2.ckpt"
    nested.parent.mkdir()
    nested.write_bytes(b"w")
    assert resolve_weights(tmp_path) == nested


def test_refuses_to_choose_between_checkpoints(tmp_path):
    """Silently verifying the wrong checkpoint is worse than failing."""
    (tmp_path / "a.ckpt").write_bytes(b"a")
    (tmp_path / "b.ckpt").write_bytes(b"b")
    with pytest.raises(ValueError, match="2 checkpoints"):
        resolve_weights(tmp_path)


def test_missing_directory_is_explicit(tmp_path):
    with pytest.raises(FileNotFoundError, match="does not exist"):
        resolve_weights(tmp_path / "absent")


def test_empty_directory_is_explicit(tmp_path):
    with pytest.raises(FileNotFoundError, match="no .ckpt found"):
        resolve_weights(tmp_path)


def test_named_override_wins(tmp_path, monkeypatch):
    (tmp_path / "a.ckpt").write_bytes(b"a")
    (tmp_path / "b.ckpt").write_bytes(b"b")  # ambiguous without the override
    chosen = tmp_path / "a.ckpt"
    monkeypatch.setenv("BOLTZ_WEIGHTS", str(chosen))
    assert resolve_weights(tmp_path) == chosen


def test_named_override_must_exist(tmp_path, monkeypatch):
    monkeypatch.setenv("BOLTZ_WEIGHTS", str(tmp_path / "gone.ckpt"))
    with pytest.raises(FileNotFoundError, match="not a file"):
        resolve_weights(tmp_path)


def test_cache_env_is_used_when_no_dir_passed(tmp_path, monkeypatch):
    ckpt = tmp_path / "boltz2.ckpt"
    ckpt.write_bytes(b"w")
    monkeypatch.setenv("BOLTZ_CACHE", str(tmp_path))
    monkeypatch.delenv("BOLTZ_WEIGHTS", raising=False)
    assert resolve_weights() == ckpt
