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
    """Serve fake upstream files and record the requested URLs."""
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
    assert len(requests) == len(contents)
    assert all(backend.SCJOINT_COMMIT in url for url in requests)

    assert download_scjoint(data_home=tmp_path) == path
    assert len(requests) == len(contents)
    download_scjoint(data_home=tmp_path, force=True)
    assert len(requests) == 2 * len(contents)
    assert [p.name for p in path.parent.iterdir()] == [backend.SCJOINT_COMMIT]


def test_download_repairs_missing_file(tmp_path, remote):
    contents, requests = remote
    path = download_scjoint(data_home=tmp_path)
    (path / "main.py").unlink()
    requests.clear()
    download_scjoint(data_home=tmp_path)
    assert len(requests) == 1
    assert (path / "main.py").read_bytes() == contents["main.py"]


def test_download_failure_leaves_cache_empty(tmp_path, monkeypatch):
    def offline(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(urllib.request, "urlopen", offline)
    with pytest.raises(RuntimeError, match="Failed to download"):
        download_scjoint(data_home=tmp_path)
    assert snapshot(tmp_path) == {}


def test_download_uses_environment_cache(tmp_path, remote, monkeypatch):
    monkeypatch.setenv("SCDESIGNER_DATA", str(tmp_path / "env"))
    assert download_scjoint().parent.parent == tmp_path / "env"
    assert download_scjoint(data_home=tmp_path / "arg").parent.parent == tmp_path / "arg"


def test_validate_source_dir(tmp_path):
    source = make_source(tmp_path / "source")
    assert backend.validate_source_dir(str(source)) == source
    with pytest.raises(FileNotFoundError, match="not a directory"):
        backend.validate_source_dir(tmp_path / "absent")
    (source / "util" / "knn.py").unlink()
    with pytest.raises(FileNotFoundError, match="util/knn.py"):
        backend.validate_source_dir(source)


def test_resolve_source_dir(tmp_path, monkeypatch):
    source = make_source(tmp_path / "source")
    calls = []
    monkeypatch.setattr(
        backend, "download_scjoint", lambda **kwargs: calls.append(kwargs) or tmp_path
    )
    assert backend.resolve_source_dir(source) == source
    assert calls == []
    assert backend.resolve_source_dir(data_home="home") == tmp_path
    assert calls == [{"data_home": "home"}]


def test_prepare_run_dir_patches_copy_only(tmp_path):
    source = make_source(tmp_path / "source")
    (source / "data.zip").write_text("not needed")
    before = snapshot(source)
    run_dir = tmp_path / "run"
    backend.prepare_run_dir(source, run_dir)

    assert set(snapshot(run_dir)) == set(backend.SCJOINT_FILES)
    utils = (run_dir / "util" / "utils.py").read_text()
    assert "stty" not in utils
    assert backend.TERM_WIDTH_CALL in utils
    assert snapshot(source) == before


def test_write_config(tmp_path, monkeypatch):
    in_dir = tmp_path / "in put's \"dir\" \\n"
    in_dir.mkdir()
    backend.write_config(
        tmp_path, in_dir=in_dir, n_genes=7, n_types=3,
        batch_size=4, epochs_stage1=5, epochs_stage3=6, seed=8,
    )
    monkeypatch.setattr(np, "float", float, raising=False)
    namespace = {}
    exec((tmp_path / "config.py").read_text(), namespace)
    config = namespace["Config"]()

    assert config.use_cuda is False
    assert config.device == torch.device("cpu")
    assert config.embedding_size == 64
    assert config.rna_paths == [str(in_dir.resolve() / "rna_matrix.npz")]
    assert config.rna_labels == [str(in_dir.resolve() / "rna_labels.txt")]
    assert config.atac_paths == [str(in_dir.resolve() / "atac_matrix.npz")]
    assert (config.input_size, config.number_of_class, config.batch_size) == (7, 3, 4)
    assert (config.epochs_stage1, config.epochs_stage3, config.seed) == (5, 6, 8)


def fake_main(record, n_rna, n_atac, n_columns=64, fail=False):
    def run(command, *, cwd, check, **kwargs):
        cwd = Path(cwd)
        in_dir = cwd.parent / "inputs"
        record.update(
            command=command,
            tmp=cwd.parent,
            rna=sparse.load_npz(in_dir / "rna_matrix.npz").toarray(),
            atac=sparse.load_npz(in_dir / "atac_matrix.npz").toarray(),
            labels=np.loadtxt(in_dir / "rna_labels.txt", ndmin=1),
            has_config=(cwd / "config.py").is_file(),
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


def run_fake(source, rna, atac):
    return backend.run_scjoint(
        source, rna, atac, np.zeros(rna.shape[0]), n_genes=rna.shape[1], n_types=1
    )


@pytest.mark.parametrize("n_rna, n_atac", [(3, 2), (1, 1)])
def test_run_scjoint(tmp_path, monkeypatch, n_rna, n_atac):
    source = make_source(tmp_path / "source")
    before = snapshot(source)
    record = {}
    monkeypatch.setattr(subprocess, "run", fake_main(record, n_rna, n_atac))
    rna_input = sparse.csr_matrix(np.eye(n_rna, 4, dtype=np.int8))
    atac_input = sparse.csr_matrix(np.ones((n_atac, 4), dtype=np.int8))

    rna, atac = run_fake(source, rna_input, atac_input)

    assert rna.shape == (n_rna, 64)
    assert atac.shape == (n_atac, 64)
    assert record["command"] == [sys.executable, "main.py"]
    assert record["has_config"]
    np.testing.assert_array_equal(record["rna"], rna_input.toarray())
    np.testing.assert_array_equal(record["atac"], atac_input.toarray())
    assert len(record["labels"]) == n_rna
    assert not record["tmp"].exists()
    assert snapshot(source) == before


def test_run_scjoint_failure_cleans_up(tmp_path, monkeypatch):
    source = make_source(tmp_path / "source")
    before = snapshot(source)
    record = {}
    monkeypatch.setattr(subprocess, "run", fake_main(record, 2, 2, fail=True))
    with pytest.raises(RuntimeError, match="boom in scJoint"):
        run_fake(source, np.ones((2, 3)), np.ones((2, 3)))
    assert not record["tmp"].exists()
    assert snapshot(source) == before


@pytest.mark.parametrize("n_rows, n_columns", [(3, 64), (2, 63)])
def test_run_scjoint_checks_shape(tmp_path, monkeypatch, n_rows, n_columns):
    source = make_source(tmp_path / "source")
    record = {}
    monkeypatch.setattr(subprocess, "run", fake_main(record, n_rows, 2, n_columns))
    with pytest.raises(RuntimeError, match="expected"):
        run_fake(source, np.ones((2, 3)), np.ones((2, 3)))
    assert not record["tmp"].exists()
