"""Fetching and running scJoint, without network access or real training."""

import io
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import sparse

from scdesigner.integrators import _scjoint_backend as backend
from scdesigner.integrators import download_scjoint


def fake_contents():
    contents = {name: f"# {name}\n".encode() for name in backend.SCJOINT_FILES}
    contents["util/utils.py"] = f"import os\n    {backend.STTY_CALL}\n".encode()
    return contents


def make_source(root):
    for name, content in fake_contents().items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return root


def snapshot(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.fixture
def remote(monkeypatch):
    contents = fake_contents()
    requests = []

    def urlopen(request, timeout=None):
        requests.append(request.full_url)
        name = request.full_url.split(backend.SCJOINT_COMMIT + "/")[1]
        return io.BytesIO(contents[name])

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return contents, requests


def test_download_then_reuse(tmp_path, remote):
    contents, requests = remote
    path = download_scjoint(data_home=tmp_path)
    assert path == tmp_path / "scjoint" / backend.SCJOINT_COMMIT
    assert snapshot(path) == contents

    assert download_scjoint(data_home=tmp_path) == path
    assert len(requests) == len(contents)
    download_scjoint(data_home=tmp_path, force=True)
    assert len(requests) == 2 * len(contents)


def test_download_failure_leaves_cache_empty(tmp_path, monkeypatch):
    def offline(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(urllib.request, "urlopen", offline)
    with pytest.raises(RuntimeError):
        download_scjoint(data_home=tmp_path)
    assert snapshot(tmp_path) == {}


def test_source_dir_override_and_validation(tmp_path, monkeypatch):
    source = make_source(tmp_path / "source")
    monkeypatch.setattr(
        backend, "download_scjoint", lambda **kwargs: pytest.fail("should not download")
    )
    assert backend.resolve_source_dir(source) == source
    with pytest.raises(FileNotFoundError):
        backend.resolve_source_dir(tmp_path / "absent")
    (source / "util" / "knn.py").unlink()
    with pytest.raises(FileNotFoundError):
        backend.resolve_source_dir(source)


def fake_main(record, n_rna, n_atac, n_columns=64, fail=False):
    def run(command, *, cwd, check, **kwargs):
        cwd = Path(cwd)
        in_dir = cwd.parent / "inputs"
        namespace = {}
        exec((cwd / "config.py").read_text(), namespace)
        record.update(
            command=command,
            tmp=cwd.parent,
            config=namespace["Config"](),
            utils=(cwd / "util" / "utils.py").read_text(),
            files=set(snapshot(cwd)),
            rna=sparse.load_npz(in_dir / "rna_matrix.npz").toarray(),
            atac=sparse.load_npz(in_dir / "atac_matrix.npz").toarray(),
        )
        assert check
        if fail:
            raise subprocess.CalledProcessError(1, command, stderr="boom in scJoint")
        (cwd / "output").mkdir()
        for name, n in [("rna", n_rna), ("atac", n_atac)]:
            values = np.arange(n * n_columns, dtype=float).reshape(n, n_columns)
            np.savetxt(cwd / "output" / f"{name}_matrix_embeddings.txt", values)
        return subprocess.CompletedProcess(command, 0)

    return run


def test_run_scjoint_is_isolated_and_cpu_only(tmp_path, monkeypatch):
    source = make_source(tmp_path / "source's dir")
    (source / "data.zip").write_text("not needed")
    before = snapshot(source)
    record = {}
    monkeypatch.setattr(np, "float", float, raising=False)
    monkeypatch.setattr(subprocess, "run", fake_main(record, 1, 1))
    rna_input = sparse.csr_matrix(np.eye(1, 4, dtype=np.int8))
    atac_input = sparse.csr_matrix(np.ones((1, 4), dtype=np.int8))

    rna, atac = backend.run_scjoint(
        source, rna_input, atac_input, [0], n_genes=4, n_types=1
    )

    assert rna.shape == (1, 64) and atac.shape == (1, 64)
    assert record["command"] == [sys.executable, "main.py"]
    assert "data.zip" not in record["files"]
    assert "stty" not in record["utils"]
    assert record["config"].use_cuda is False
    assert record["config"].device == torch.device("cpu")
    np.testing.assert_array_equal(record["rna"], rna_input.toarray())
    np.testing.assert_array_equal(record["atac"], atac_input.toarray())
    assert not record["tmp"].exists()
    assert snapshot(source) == before


def test_run_scjoint_failure_cleans_up_and_validates_shape(tmp_path, monkeypatch):
    source = make_source(tmp_path / "source")
    record = {}
    monkeypatch.setattr(subprocess, "run", fake_main(record, 2, 2, fail=True))
    with pytest.raises(RuntimeError):
        backend.run_scjoint(source, np.ones((2, 3)), np.ones((2, 3)), [0, 0], n_genes=3, n_types=1)
    assert not record["tmp"].exists()

    monkeypatch.setattr(subprocess, "run", fake_main(record, 2, 2, n_columns=63))
    with pytest.raises(RuntimeError):
        backend.run_scjoint(source, np.ones((2, 3)), np.ones((2, 3)), [0, 0], n_genes=3, n_types=1)
    assert not record["tmp"].exists()
