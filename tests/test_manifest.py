import json

import pytest

from triplicate.manifest import Manifest, replicate_manifests, sha256_text

DIGEST = "sha256:" + "a" * 64


def make(**overrides) -> Manifest:
    base = dict(
        model="boltz",
        model_version="2.0.0",
        weights_sha256="b" * 64,
        container_digest=DIGEST,
        seed=0,
        input_sha256=sha256_text("MVHLTPEEK"),
    )
    base.update(overrides)
    return Manifest(**base)


def test_run_id_is_stable_across_instances():
    assert make().run_id == make().run_id


def test_run_id_changes_with_seed():
    assert make(seed=0).run_id != make(seed=1).run_id


def test_run_id_ignores_dict_insertion_order():
    a = make(extra={"device": "a100", "steps": 200})
    b = make(extra={"steps": 200, "device": "a100"})
    assert a.run_id == b.run_id


def test_mutable_tag_is_rejected():
    with pytest.raises(ValueError, match="immutable digest"):
        make(container_digest="latest")


def test_roundtrip_preserves_run_id(tmp_path):
    original = make(extra={"steps": 50})
    path = tmp_path / "manifest.json"
    original.write(path)
    assert Manifest.read(path).run_id == original.run_id


def test_unreadable_schema_version_is_refused(tmp_path):
    path = tmp_path / "manifest.json"
    payload = json.loads(make().canonical_json())
    payload["schema_version"] = 99
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="schema v99"):
        Manifest.read(path)


def test_replicates_differ_only_by_seed():
    reps = replicate_manifests(make(), 3)
    assert [r.seed for r in reps] == [0, 1, 2]
    assert len({r.run_id for r in reps}) == 3
    assert len({r.weights_sha256 for r in reps}) == 1


def test_replicate_set_needs_at_least_two():
    with pytest.raises(ValueError, match="at least 2"):
        replicate_manifests(make(), 1)


def test_replicates_do_not_share_mutable_extra():
    base = make(extra={"steps": 10})
    reps = replicate_manifests(base, 2)
    reps[0].extra["steps"] = 999
    assert reps[1].extra["steps"] == 10
    assert base.extra["steps"] == 10
