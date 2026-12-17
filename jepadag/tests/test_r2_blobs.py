"""Content-addressed blobs (backlog P-09 / IN-05, G5-07, G2-08, G3-04): the store, the
reference value type, JSON and tensor payloads, run verification, and the opt-in INTACT
codec (requests carry references; a shared observation is stored once)."""

from __future__ import annotations

import copy
import hashlib
import os
import pickle

import pytest

from jepadag.activities import activity_key
from jepadag.blobs import (
    BLOB_CODEC,
    BlobRef,
    CorruptBlob,
    DirectoryBlobStore,
    MemoryBlobStore,
    MissingBlob,
    SQLiteBlobStore,
    get_bytes,
    get_json,
    get_tensor_bytes,
    iter_blob_refs,
    put_bytes,
    put_json,
    put_tensor_bytes,
    resolve_refs,
    run_blob_refs,
    verify_blobs,
)
from jepadag.canonical import SerializationError, canonical_dumps, canonical_loads, decode, to_canonical
from jepadag.graph import NodeSpec
from jepadag.log import EventType, MemoryLog
from jepadag.runner import Runner, verify_run

from ._core_fixtures import events_of


@pytest.fixture(params=["memory", "directory", "sqlite"])
def store(request, tmp_path):
    if request.param == "memory":
        return MemoryBlobStore()
    if request.param == "directory":
        return DirectoryBlobStore(str(tmp_path / "blobs"))
    return SQLiteBlobStore(str(tmp_path / "blobs.sqlite"))


# ============================================================ the store


def test_bytes_are_held_by_sha256_and_stored_once(store):
    data = b"observation" * 1000
    digest = store.put(data)
    assert digest == hashlib.sha256(data).hexdigest()
    assert store.put(bytearray(data)) == digest and store.put(memoryview(data)) == digest
    assert store.get(digest) == data and digest in store and store.has(digest)
    assert len(store) == 1 and store.digests() == [digest] and store.total_bytes() == len(data)
    assert (store.puts, store.stored, store.bytes_in) == (3, 1, 3 * len(data))
    empty = store.put(b"")
    assert store.get(empty) == b"" and len(store) == 2
    with pytest.raises(TypeError):
        store.put("text")


def test_a_missing_blob_is_a_named_failure(store):
    with pytest.raises(MissingBlob) as err:
        store.get("a" * 64)
    assert err.value.sha256 == "a" * 64
    with pytest.raises(MissingBlob):
        store.get("not a digest")
    assert not store.has("a" * 64) and "zz" not in store


def test_persistent_stores_survive_reopening(tmp_path):
    folder, path = str(tmp_path / "d"), str(tmp_path / "b.sqlite")
    first, second = DirectoryBlobStore(folder), SQLiteBlobStore(path)
    digest = first.put(b"abc")
    assert second.put(b"abc") == digest
    second.close()
    assert DirectoryBlobStore(folder).get(digest) == b"abc"
    assert SQLiteBlobStore(path).get(digest) == b"abc"
    assert os.path.isfile(os.path.join(folder, digest[:2], digest))
    assert not [n for n in os.listdir(os.path.join(folder, digest[:2])) if n.startswith(".tmp-")]


def test_corrupted_bytes_are_never_returned(tmp_path):
    folder = DirectoryBlobStore(str(tmp_path / "d"))
    digest = folder.put(b"good bytes")
    with open(os.path.join(folder.root, digest[:2], digest), "wb") as handle:
        handle.write(b"evil bytes")
    with pytest.raises(CorruptBlob) as err:
        folder.get(digest)
    assert err.value.sha256 == digest
    sql = SQLiteBlobStore(":memory:")
    digest = sql.put(b"good bytes")
    sql._conn.execute("UPDATE blobs SET data = ? WHERE sha256 = ?", (b"evil", digest))
    with pytest.raises(CorruptBlob):
        sql.get(digest)
    memory = MemoryBlobStore()
    ref = put_bytes(memory, b"12345")
    memory._blobs[ref.sha256] = b"54321"
    with pytest.raises(CorruptBlob):
        get_bytes(memory, ref)


# ============================================================ the reference value type


def test_a_reference_is_a_small_canonical_object():
    store = MemoryBlobStore()
    ref = put_bytes(store, b"x" * 100_000, media="bytes", meta={"note": "big"})
    tree = to_canonical({"obs": ref})
    assert tree == {"obs": {"__codec__": BLOB_CODEC, "sha256": ref.sha256, "size": 100_000,
                            "media": "bytes", "meta": {"note": "big"}}}
    assert len(canonical_dumps({"obs": ref})) < 200
    back = decode(tree)["obs"]
    assert isinstance(back, BlobRef) and back == ref and hash(back) == hash(ref)
    assert to_canonical(tree) == tree  # an envelope passes through unchanged
    assert decode(canonical_loads(canonical_dumps(ref))) == ref
    assert ref.envelope() == tree["obs"] and BlobRef.from_fields(tree["obs"]) == ref
    assert copy.deepcopy(ref) is ref and pickle.loads(pickle.dumps(ref)) == ref
    assert "size=100000" in repr(ref)


def test_reference_equality_covers_all_four_fields():
    base = BlobRef("a" * 64, 3, "bytes", {"k": 1})
    assert base == BlobRef("a" * 64, 3, "bytes", {"k": 1})
    for other in (BlobRef("b" * 64, 3, "bytes", {"k": 1}), BlobRef("a" * 64, 4, "bytes", {"k": 1}),
                  BlobRef("a" * 64, 3, "json", {"k": 1}), BlobRef("a" * 64, 3, "bytes", {"k": 2}),
                  BlobRef("a" * 64, 3, "bytes")):
        assert base != other
        assert canonical_dumps(base) != canonical_dumps(other)
    meta = base.meta
    meta["k"] = 99
    assert base.meta == {"k": 1}
    with pytest.raises(AttributeError):
        base.size = 9


@pytest.mark.parametrize("args", [
    ("A" * 64, 1), ("a" * 63, 1), ("a" * 64, -1), ("a" * 64, 1.0), ("a" * 64, True),
    ("a" * 64, 1, ""), ("a" * 64, 1, "bytes", [1]), ("a" * 64, 1, "bytes", {"__codec__": "bytes", "data": ""}),
])
def test_malformed_references_are_refused(args):
    with pytest.raises(ValueError):
        BlobRef(*args)


@pytest.mark.parametrize("envelope", [
    {"__codec__": "blob", "sha256": "a" * 64, "size": 1, "media": "bytes"},
    {"__codec__": "blob", "sha256": "a" * 64, "size": 1, "media": "bytes", "meta": {}, "extra": 1},
    {"__codec__": "blob", "sha256": "nope", "size": 1, "media": "bytes", "meta": {}},
    {"__codec__": "blob", "sha256": "a" * 64, "size": 1, "media": "bytes", "meta": []},
])
def test_malformed_envelopes_do_not_enter_a_log(envelope):
    with pytest.raises(SerializationError):
        to_canonical({"x": envelope})
    with pytest.raises(SerializationError):
        decode(envelope)
    with pytest.raises(SerializationError):
        list(iter_blob_refs({"x": envelope}))


# ============================================================ JSON and tensor payloads


def test_json_payloads_round_trip_and_equal_values_share_a_blob(store):
    history = {"turns": [{"role": "user", "text": "hi"}, {"role": "s1", "plan": [0.5, -0.0, 1e-300]}],
               "raw": b"\x00\x01", "n": 3}
    ref = put_json(store, history)
    assert ref.media == "json" and get_json(store, ref) == history
    assert put_json(store, {"n": 3, "raw": b"\x00\x01", "turns": history["turns"]}) == ref
    assert len(store) == 1
    assert put_json(store, history, meta={"what": "history"}) != ref and len(store) == 1
    with pytest.raises(ValueError):
        get_json(store, put_bytes(store, b"{}"))
    with pytest.raises(SerializationError):
        put_json(store, {"x": object()})
    # Bytes that are not canonical JSON under a "json" reference are corrupt, by name.
    raw = b'{"b": 1, "a": 2}'
    store.put(raw)
    with pytest.raises(CorruptBlob):
        get_json(store, BlobRef(hashlib.sha256(raw).hexdigest(), len(raw), "json"))


def test_tensor_payloads_carry_dtype_and_shape_in_the_reference(store):
    data = bytes(range(24))
    ref = put_tensor_bytes(store, data, "float32", [2, 3])
    assert ref.media == "tensor" and ref.meta == {"dtype": "float32", "shape": [2, 3]} and ref.size == 24
    assert get_tensor_bytes(store, ref) == (data, "float32", [2, 3])
    # Same bytes, other shape: another reference, the same blob.
    other = put_tensor_bytes(store, data, "float32", (3, 2))
    assert other != ref and other.sha256 == ref.sha256 and len(store) == 1
    assert put_tensor_bytes(store, b"", "int64", [0, 4]).size == 0
    for bad in ((data, "float32", [5]), (data, "float128", [2, 3]), (data, "float32", [2, -3]),
                (data, "float32", "23"), (data, "float32", [2.0, 3])):
        with pytest.raises(ValueError):
            put_tensor_bytes(store, *bad)
    with pytest.raises(ValueError):
        get_tensor_bytes(store, put_bytes(store, data))
    lying = BlobRef(ref.sha256, 24, "tensor", {"dtype": "float64", "shape": [2, 3]})
    with pytest.raises(CorruptBlob):
        get_tensor_bytes(store, lying)


def test_resolve_refs_replaces_references_or_refuses():
    store = MemoryBlobStore()
    inner = put_json(store, {"deep": [1, 2]})
    outer = put_json(store, {"inner": inner, "k": "v"})
    raw = put_bytes(store, b"raw")
    tensor = put_tensor_bytes(store, b"\x00" * 4, "float32", [1])
    value = {"a": outer, "b": [raw, 7], "c": "text"}
    assert resolve_refs(store, value) == {"a": {"inner": {"deep": [1, 2]}, "k": "v"}, "b": [b"raw", 7], "c": "text"}
    with pytest.raises(ValueError, match="no decoder"):
        resolve_refs(store, {"t": tensor})
    seen = resolve_refs(store, {"t": tensor}, decoders={"tensor": lambda s, r: ("tensor", r.meta["shape"])})
    assert seen == {"t": ("tensor", [1])}
    with pytest.raises(MissingBlob):
        resolve_refs(MemoryBlobStore(), value)


# ============================================================ runs with references


def _blob_world(store, *, k=6, observation=None):
    """K candidate nodes share one large observation; each activity request carries it."""
    observation = observation if observation is not None else {"pixels": list(range(5000)), "goal": "g" * 2000}
    calls = {"score": 0}

    def score(ctx):
        obs = ctx.params["obs"]
        request = {"op": "score", "obs": obs, "candidate": ctx.params["i"]}

        def compute():
            calls["score"] += 1
            value = get_json(store, obs) if isinstance(obs, BlobRef) else obs
            return {"energy": float(len(value["pixels"]) + ctx.params["i"])}

        return {"energy": ctx.record("wm", request, compute, cost=1.0)["energy"], "obs": obs}

    def merge(ctx):
        energies = {n: out["energy"] for n, out in ctx.inputs.items()}
        return {"chosen": min(energies, key=energies.get)}

    def specs(obs):
        nodes = [NodeSpec(f"c{i:02d}", "score", params={"obs": obs, "i": i}) for i in range(k)]
        return nodes + [NodeSpec("phi", "merge", inputs=tuple(f"c{i:02d}" for i in range(k)))]

    runner = Runner(MemoryLog(), {"score": score, "merge": merge})
    return runner, specs, observation, calls


def _log_bytes(log, run_id):
    return sum(len(canonical_dumps(e.payload)) for e in log.read(run_id))


def test_a_pool_sharing_one_observation_stores_it_once():
    store = MemoryBlobStore()
    k = 12
    runner, specs, observation, _ = _blob_world(store, k=k)
    inline = runner.run(specs(observation))
    ref = put_json(store, observation)
    by_ref = runner.run(specs(ref))
    assert inline.output("phi.g1") == by_ref.output("phi.g1")
    assert len(store) == 1 and store.stored == 1
    report = verify_blobs(runner.log, by_ref.run_id, store=store)
    assert report.ok and report.distinct == 1 and report.referenced_bytes == ref.size
    # params, the activity request and the echoed output of every candidate mention it.
    assert report.mentions >= 3 * k
    assert report.inline_bytes_avoided == (report.mentions - 1) * ref.size
    assert _log_bytes(runner.log, by_ref.run_id) * 10 < _log_bytes(runner.log, inline.run_id)
    assert verify_blobs(runner.log, inline.run_id, store=store).mentions == 0
    assert verify_run(runner.log, by_ref.run_id, strict=True).ok


def test_the_same_value_gives_the_same_reference_and_the_same_activity_key():
    store, other_store = MemoryBlobStore(), MemoryBlobStore()
    observation = {"pixels": [1, 2, 3], "goal": "g"}
    ref, again = put_json(store, observation), put_json(other_store, dict(reversed(list(observation.items()))))
    assert ref == again
    key = activity_key("wm", {"op": "score", "obs": ref})
    assert key == activity_key("wm", {"op": "score", "obs": again})
    # By reference and inline are different content addresses: blobs on never replays blobs off.
    assert key != activity_key("wm", {"op": "score", "obs": observation})
    assert key != activity_key("wm", {"op": "score", "obs": put_json(store, {"pixels": [1, 2, 4], "goal": "g"})})


def test_event_hashes_cover_the_reference_so_runs_are_digest_deterministic():
    store_a, store_b = MemoryBlobStore(), MemoryBlobStore()
    runner_a, specs_a, observation, _ = _blob_world(store_a)
    runner_b, specs_b, _, _ = _blob_world(store_b)
    a = runner_a.run(specs_a(put_json(store_a, observation)))
    b = runner_b.run(specs_b(put_json(store_b, observation)))
    assert a.run_id == b.run_id and a.digest == b.digest
    changed = dict(observation, goal="other")
    runner_c, specs_c, _, _ = _blob_world(store_a)
    c = runner_c.run(specs_c(put_json(store_a, changed)))
    assert c.digest != a.digest and c.run_id != a.run_id


def test_counterfactual_and_verification_work_without_the_blob_store_until_a_value_is_read():
    store = MemoryBlobStore()
    runner, specs, observation, calls = _blob_world(store, k=4)
    ref = put_json(store, observation)
    source = runner.run(specs(ref))
    assert calls["score"] == 4
    # The blob store is emptied: the log still verifies, and pinned replay still works
    # (the executors pass the reference along; only a fresh model call would read it).
    store._blobs.clear()
    assert verify_run(runner.log, source.run_id, strict=True).ok
    cf = runner.counterfactual(source.run_id, remove=["c00.g0"], pinned_mode="replay")
    assert calls["score"] == 4 and cf.replay.ok
    # A re-executed candidate needs the value: the node fails with the named error.
    cf2 = runner.counterfactual(source.run_id, resample=["c01.g0"])
    failed = [e.payload for e in events_of(runner.log, cf2.run_id, EventType.NODE_FAILED)]
    assert failed and failed[-1]["error"]["type"] == "MissingBlob"
    assert cf2.status == "partial"


def test_verify_blobs_names_missing_and_corrupt_blobs_without_raising():
    store = MemoryBlobStore()
    runner, specs, observation, _ = _blob_world(store, k=3)
    ref = put_json(store, observation)
    run = runner.run(specs(ref))
    mentions = run_blob_refs(runner.log, run.run_id)
    assert {m["ref"] for m in mentions} == {ref} and mentions[0]["type"] == EventType.RUN_STARTED

    empty = verify_blobs(runner.log, run.run_id, store=MemoryBlobStore())
    assert not empty.ok and [p["code"] for p in empty.problems] == ["missing_blob"]
    assert empty.problems[0]["sha256"] == ref.sha256 and empty.problems[0]["seq"] == 0

    good = store._blobs[ref.sha256]
    store._blobs[ref.sha256] = good[:-1] + b"X"
    assert [p["code"] for p in verify_blobs(runner.log, run.run_id, store=store).problems] == ["corrupt_blob"]
    store._blobs[ref.sha256] = good
    assert verify_blobs(runner.log, run.run_id, store=store).ok
    with pytest.raises(ValueError):
        verify_blobs(runner.log, "nope", store=store)
    with pytest.raises(TypeError):
        verify_blobs(runner.log, run.run_id, store=object())


def test_verify_blobs_checks_size_media_and_nested_references():
    store = MemoryBlobStore()
    inner = put_json(store, {"x": 1})
    outer = put_json(store, {"inner": inner})
    tensor = put_tensor_bytes(store, b"\x00" * 8, "float32", [2])
    wrong_size = BlobRef(inner.sha256, inner.size + 1, "bytes")
    lying_tensor = BlobRef(tensor.sha256, 8, "tensor", {"dtype": "float64", "shape": [2]})
    not_json = BlobRef(tensor.sha256, 8, "json")

    def node(ctx):
        return {"refs": ctx.params["refs"]}

    runner = Runner(MemoryLog(), {"node": node})

    def codes(refs, **kwargs):
        run = runner.run([NodeSpec("n", "node", params={"refs": refs})])
        report = verify_blobs(runner.log, run.run_id, store=kwargs.pop("store", store), **kwargs)
        return report, sorted({p["code"] for p in report.problems})

    report, found = codes([outer, tensor])
    assert report.ok and report.distinct == 2
    assert codes([wrong_size])[1] == ["size_mismatch"]
    assert codes([lying_tensor])[1] == ["corrupt_blob"]
    assert codes([not_json])[1] == ["corrupt_blob"]
    # The outer blob is there, the one it mentions is not.
    partial = MemoryBlobStore()
    partial.put(store.get(outer.sha256))
    assert codes([outer], store=partial)[1] == ["nested_missing_blob"]
    assert codes([outer], store=partial, nested=False)[0].ok


def test_blobs_off_changes_nothing():
    """A run that mentions no reference has the bytes it always had: importing the blob
    module adds a codec, not a field."""
    def node(ctx):
        return {"v": ctx.record("k", {"x": [1, 2, 3]}, lambda: {"y": 1})["y"]}

    runner = Runner(MemoryLog(), {"node": node})
    run = runner.run([NodeSpec("n", "node")])
    text = "".join(canonical_dumps(e.payload) for e in runner.log.read(run.run_id))
    assert f'"{BLOB_CODEC}"' not in text and run_blob_refs(runner.log, run.run_id) == []
    recorded = events_of(runner.log, run.run_id, EventType.ACTIVITY_RECORDED)[0].payload
    assert recorded["key"] == activity_key("k", {"x": [1, 2, 3]})
    assert set(recorded) == {"key", "kind", "request", "result", "fingerprint", "cost", "attempt"}


# ============================================================ the INTACT codec (torch)


def _intact():
    pytest.importorskip("torch")
    import jepadag.adapters.intact as intact

    return intact


def test_tensor_blob_round_trips_bit_exactly_and_equal_tensors_share_a_reference():
    intact = _intact()
    import torch

    store = MemoryBlobStore()
    tensor = torch.randn((2, 3, 4), generator=torch.Generator().manual_seed(3))
    ref = intact.tensor_blob(store, tensor)
    assert ref.media == "tensor" and ref.meta == {"dtype": "float32", "shape": [2, 3, 4]}
    back = intact.blob_tensor(store, ref)
    assert back.dtype == tensor.dtype and torch.equal(back, tensor)
    assert intact.tensor_bytes(back) == intact.tensor_bytes(tensor)
    # Same values through another memory layout or a copy: the same reference, one blob.
    assert intact.tensor_blob(store, tensor.clone()) == ref
    assert intact.tensor_blob(store, tensor.transpose(0, 1).transpose(0, 1)) == ref
    assert len(store) == 1
    assert intact.tensor_blob(store, tensor + 1) != ref
    assert intact.tensor_blob(store, tensor.double()) != ref
    for value in (torch.tensor([True, False]), torch.arange(5), torch.zeros((0, 3)), torch.tensor(-0.0)):
        again = intact.blob_tensor(store, intact.tensor_blob(store, value))
        assert again.dtype == value.dtype and again.shape == value.shape
        assert intact.tensor_bytes(again) == intact.tensor_bytes(value)
    with pytest.raises(TypeError):
        intact.tensor_blob(store, [1, 2])
    with pytest.raises(MissingBlob):
        intact.blob_tensor(MemoryBlobStore(), ref)


K = 6


def _intact_pool(blobs, *, by_ref_params=False, seed=0):
    """One proposer plan, K verifier nodes scoring it under one shared observation."""
    intact = _intact()
    model = intact.tiny_intact(seed)
    info = intact.tiny_info(70 + seed, batch=1)
    proposer = intact.IntactProposerExecutor(model, horizon=4, blobs=blobs)
    verifier = intact.IntactVerifierExecutor(model, blobs=blobs)

    def merge(ctx):
        energies = {n: out["energy"] for n, out in ctx.completed_inputs().items()}
        return {"chosen": min(energies, key=lambda n: (energies[n], n)), "energies": energies}

    runner = Runner(MemoryLog(), {"prop": proposer, "wm": verifier, "merge": merge}, run_seed=3)
    carried = {k: intact.tensor_blob(blobs, v) for k, v in info.items()} if by_ref_params else info
    specs = [
        NodeSpec(f"prop_{i:02d}", "prop",
                 params={"info": carried, "noise_std": 0.0 if i == 0 else 0.2, "noise_material": f"m{i}"})
        for i in range(K)
    ]
    specs += [NodeSpec(f"wm_{i:02d}", "wm", inputs=(f"prop_{i:02d}",), params={"info": carried}) for i in range(K)]
    specs.append(NodeSpec("phi", "merge", inputs=tuple(f"wm_{i:02d}" for i in range(K))))
    return intact, info, proposer, verifier, runner, specs


def _requests(log, run_id):
    return [e.payload for e in events_of(log, run_id, EventType.ACTIVITY_RECORDED)]


def test_intact_requests_carry_references_and_the_observation_is_stored_once():
    store = MemoryBlobStore()
    intact, info, proposer, verifier, runner, specs = _intact_pool(store, by_ref_params=True)
    run = runner.run(specs)
    assert run.status == "completed" and run.replay.ok
    assert proposer.model_calls == K and verifier.model_calls == K
    refs = {name: intact.tensor_blob(store, tensor) for name, tensor in info.items()}
    for payload in _requests(runner.log, run.run_id):
        request = payload["request"]
        assert decode(request["info"]) == refs
        assert "torch_tensor" not in canonical_dumps(request)  # no inline tensor in any request
        if payload["kind"] == "intact.energy":
            assert decode(request["plan"]).media == "tensor"
    # 2K activities, 2K param copies: every one names the same three observation blobs.
    report = verify_blobs(runner.log, run.run_id, store=store)
    assert report.ok
    observation_digests = {ref.sha256 for ref in refs.values()}
    plans = {decode(p["request"]["plan"]).sha256 for p in _requests(runner.log, run.run_id)
             if p["kind"] == "intact.energy"}
    assert set(store.digests()) == observation_digests | plans and len(plans) == K
    assert len(store) == 3 + K
    pixel_mentions = [m for m in run_blob_refs(runner.log, run.run_id) if m["ref"] == refs["pixels"]]
    assert len(pixel_mentions) >= 4 * K  # seeds, NODE_CREATED params and requests of 2K nodes
    assert sum(1 for d in store.digests() if d == refs["pixels"].sha256) == 1


def test_intact_blobs_on_gives_the_same_plans_and_energies_as_blobs_off():
    store = MemoryBlobStore()
    torch = pytest.importorskip("torch")
    _, _, _, _, runner_off, specs_off = _intact_pool(None)
    intact, info, _, _, runner_on, specs_on = _intact_pool(store)
    _, _, _, _, runner_ref, specs_ref = _intact_pool(store, by_ref_params=True)
    off, on, ref = runner_off.run(specs_off), runner_on.run(specs_on), runner_ref.run(specs_ref)
    assert off.output("phi.g2") == on.output("phi.g2") == ref.output("phi.g2")
    for i in range(K):
        assert torch.equal(off.output(f"prop_{i:02d}.g0")["plan"], ref.output(f"prop_{i:02d}.g0")["plan"])
    # Opt-in: with blobs off the log is what it was (tensors inline, no reference anywhere).
    assert run_blob_refs(runner_off.log, off.run_id) == []
    assert all("torch_tensor" in canonical_dumps(p["request"]) for p in _requests(runner_off.log, off.run_id))
    # Tensors passed inline in params and tensors passed by reference give the same request,
    # hence the same content key; blobs off gives another key.
    keys = lambda log, run: sorted(p["key"] for p in _requests(log, run.run_id))  # noqa: E731
    assert keys(runner_on.log, on) == keys(runner_ref.log, ref)
    assert not set(keys(runner_on.log, on)) & set(keys(runner_off.log, off))
    # References replace the tensors in params and requests: the log shrinks even for the
    # toy observation (a few hundred bytes); the saving grows with the observation size.
    assert _log_bytes(runner_ref.log, ref.run_id) < _log_bytes(runner_on.log, on.run_id) < _log_bytes(runner_off.log, off.run_id)


def test_intact_blob_runs_replay_and_counterfactual_exactly():
    store = MemoryBlobStore()
    intact, info, proposer, verifier, runner, specs = _intact_pool(store, by_ref_params=True)
    source = runner.run(specs)
    calls = (proposer.model_calls, verifier.model_calls)
    cf = runner.counterfactual(source.run_id, remove=["prop_01.g0"])
    # Everything outside the cone replays its pins: no model call, byte-identical outputs.
    assert (proposer.model_calls, verifier.model_calls) == calls
    assert cf.replay.ok and verify_run(runner.log, cf.run_id, strict=True, sources=True).ok
    assert verify_blobs(runner.log, cf.run_id, store=store).ok
    resampled = runner.counterfactual(source.run_id, resample=["wm_02.g1"])
    assert verifier.model_calls == calls[1] + 1
    assert resampled.output("wm_02.g1")["energy"] == source.output("wm_02.g1")["energy"]


def test_intact_missing_blob_fails_the_node_by_name():
    store = MemoryBlobStore()
    intact, info, proposer, verifier, runner, specs = _intact_pool(store, by_ref_params=True)
    pixels = intact.tensor_blob(store, info["pixels"])
    del store._blobs[pixels.sha256]
    run = runner.run(specs)
    assert run.status == "partial" and proposer.model_calls == 0
    failed = [e.payload for e in events_of(runner.log, run.run_id, EventType.NODE_FAILED)]
    assert {f["error"]["reason"] for f in failed if f["origin"] == "executed"} == {"missing_blob"}
    assert all(f["terminal"] for f in failed if f["origin"] == "executed")
    report = verify_blobs(runner.log, run.run_id, store=store)
    assert not report.ok and {p["code"] for p in report.problems} == {"missing_blob"}
    assert {p["sha256"] for p in report.problems} == {pixels.sha256}


def test_intact_reference_without_a_blob_store_fails_closed():
    store = MemoryBlobStore()
    intact, info, _, _, _, _ = _intact_pool(store)
    model = intact.tiny_intact(0)
    runner = Runner(MemoryLog(), {"prop": intact.IntactProposerExecutor(model, horizon=4)})
    refs = {k: intact.tensor_blob(store, v) for k, v in info.items()}
    run = runner.run([NodeSpec("p", "prop", params={"info": refs})])
    failed = events_of(runner.log, run.run_id, EventType.NODE_FAILED)[-1].payload
    assert failed["error"]["reason"] == "missing_blob" and failed["terminal"]
    with pytest.raises(TypeError):
        intact.IntactProposerExecutor(model, blobs=object())
    with pytest.raises(TypeError):
        intact.IntactVerifierExecutor(model, blobs={})
