import json
import hashlib
import multiprocessing
from time import sleep
from pathlib import Path

import pytest

from domainlib.domains.prepared import ArtifactDomain, PreparedDomain


class BytesExample(PreparedDomain):
    calls = 0

    def prepare(self, preparation):
        type(self).calls += 1
        yield preparation["value"].encode()
        yield b"second resource"


def test_cache_hit_and_metadata_only_inventory(tmp_path, monkeypatch):
    BytesExample.calls = 0
    first = BytesExample(tmp_path, {"version": 1, "value": "one"})
    second = BytesExample(tmp_path, {"value": "one", "version": 1})
    assert BytesExample.calls == 1
    assert first.path == second.path
    assert not first.cache_hit and second.cache_hit

    read = Path.read_bytes

    def metadata_only(path):
        assert path.name == "manifest.json"
        return read(path)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_bytes", metadata_only)
        opened = ArtifactDomain(first.path, expected_digest=first.digest)
        assert len(opened) == 2
        assert list(opened) == [0, 1]
    assert opened[0] == b"one"
    assert (
        BytesExample(tmp_path, {"version": 2, "value": "one"}).key != first.key
    )


def test_resource_and_manifest_digests(tmp_path):
    domain = BytesExample(tmp_path, {"value": "one"})
    with pytest.raises(ValueError, match="Artifact digest mismatch"):
        ArtifactDomain(domain.path, expected_digest="0" * 64)
    assert (
        domain.digest
        == hashlib.sha256(
            (domain.path / "manifest.json").read_bytes()
        ).hexdigest()
    )
    (domain.path / "00000000.bin").write_bytes(b"two")

    # The inventory remains readable; content integrity is checked when read.
    reopened = ArtifactDomain(domain.path)
    assert len(reopened) == 2
    with pytest.raises(ValueError, match="resource digest mismatch"):
        reopened.verify()
    with pytest.raises(KeyError):
        reopened[-1]


def test_failed_preparation_is_not_published(tmp_path):
    class Broken(PreparedDomain):
        def prepare(self, preparation):
            yield b"partial"
            raise RuntimeError("failed producer")

    with pytest.raises(RuntimeError, match="failed producer"):
        Broken(tmp_path, {})
    assert list(tmp_path.iterdir()) == []


def test_missing_explicit_artifact_is_not_generated(tmp_path):
    with pytest.raises(FileNotFoundError):
        ArtifactDomain(tmp_path / "missing")


@pytest.mark.parametrize(
    "change, error",
    [
        ({"schema": 99}, "schema"),
        ({"preparation": {"value": "wrong"}}, "preparation identity mismatch"),
    ],
)
def test_inconsistent_cache_is_not_regenerated(tmp_path, change, error):
    domain = BytesExample(tmp_path, {"value": "one"})
    calls = BytesExample.calls
    manifest = {**domain.metadata, **change}
    (domain.path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=error):
        BytesExample(tmp_path, {"value": "one"})
    assert BytesExample.calls == calls


class SharedBytes(PreparedDomain):
    def prepare(self, preparation):
        with Path(preparation["counter"]).open("a") as stream:
            stream.write("prepared\n")
        sleep(0.2)
        yield b"shared"


def prepare_shared(root, barrier, connection):
    barrier.wait(timeout=30)
    artifact = SharedBytes(
        root,
        {"counter": str(Path(root) / "counter")},
        lock_timeout=5,
    )
    connection.send((artifact.digest, artifact[0]))
    connection.close()


def test_concurrent_consumers_share_one_preparation(tmp_path):
    context = multiprocessing.get_context("spawn")
    barrier = context.Barrier(2)
    readers, processes = [], []
    try:
        for _ in range(2):
            reader, writer = context.Pipe(duplex=False)
            process = context.Process(
                target=prepare_shared,
                args=(tmp_path, barrier, writer),
            )
            process.start()
            writer.close()
            readers.append(reader)
            processes.append(process)
        assert all(reader.poll(30) for reader in readers)
        digest, record = readers[0].recv()
        assert readers[1].recv() == (digest, record)
        assert record == b"shared"
        assert (tmp_path / "counter").read_text() == "prepared\n"
    finally:
        for process in processes:
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
                process.join()
        for reader in readers:
            reader.close()
    assert all(process.exitcode == 0 for process in processes)


def test_preparation_timeout_preserves_another_producers_lock(tmp_path):
    preparation = {"value": "blocked"}
    identity = {
        "producer": f"{BytesExample.__module__}.{BytesExample.__qualname__}",
        "preparation": preparation,
    }
    encoded = json.dumps(
        identity, sort_keys=True, separators=(",", ":")
    ).encode()
    key = hashlib.sha256(encoded).hexdigest()
    lock = tmp_path / f".{key}.lock"
    lock.write_text("other producer")
    with pytest.raises(TimeoutError):
        BytesExample(tmp_path, preparation, lock_timeout=0.01)
    assert lock.read_text() == "other producer"
