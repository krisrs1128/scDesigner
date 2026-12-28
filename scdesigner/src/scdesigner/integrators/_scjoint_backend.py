"""Fetch and run a pinned copy of scJoint on CPU.

scJoint is a collection of scripts rather than an installable package. This
module caches the required files from one upstream commit, copies them into a
temporary directory, writes ``config.py``, and runs ``main.py`` in a subprocess.
"""

import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
from scipy import sparse

from ..datasets._figshare import ensure_data_home

REPO_URL = "https://github.com/SydneyBioX/scJoint"
RAW_URL = "https://raw.githubusercontent.com/SydneyBioX/scJoint"
SCJOINT_COMMIT = "cbbfa5d7e7faa35f3d725bd5257507a01a22810f"
N_DIMS = 64  # fixed in upstream networks and losses
KNN_NEIGHBORS = 30  # fixed in upstream KNN step

# Everything main.py imports, apart from the config.py that we generate.
SCJOINT_FILES = (
    "main.py",
    "util/__init__.py",
    "util/closs.py",
    "util/dataloader_stage1.py",
    "util/dataloader_stage3.py",
    "util/h5_reader.py",
    "util/knn.py",
    "util/model_regress.py",
    "util/trainingprocess_stage1.py",
    "util/trainingprocess_stage3.py",
    "util/utils.py",
)

STTY_CALL = "_, term_width = os.popen('stty size', 'r').read().split()"
TERM_WIDTH_CALL = "term_width = __import__('shutil').get_terminal_size((80, 24)).columns"

CONFIG_TEMPLATE = """\
import numpy as np
import torch

np.float = float  # scJoint dataloaders still use np.float


class Config:
    def __init__(self):
        self.use_cuda = False
        self.threads = 1
        self.device = torch.device('cpu')
        self.number_of_class = {n_types}
        self.input_size = {n_genes}
        self.rna_paths = [{rna_path}]
        self.rna_labels = [{rna_labels_path}]
        self.atac_paths = [{atac_path}]
        self.atac_labels = []
        self.rna_protein_paths = []
        self.atac_protein_paths = []
        self.batch_size = {batch_size}
        self.lr_stage1 = 0.01
        self.lr_stage3 = 0.01
        self.lr_decay_epoch = 20
        self.epochs_stage1 = {epochs_stage1}
        self.epochs_stage3 = {epochs_stage3}
        self.p = 0.8
        self.embedding_size = {n_dims}
        self.momentum = 0.9
        self.center_weight = 1
        self.with_crossentorpy = True
        self.seed = {seed}
        self.checkpoint = ''
"""


def download_scjoint(
    *,
    data_home: str | os.PathLike | None = None,
    force: bool = False,
) -> Path:
    """Cache the pinned scJoint source files under ``<data_home>/scjoint/<commit>/``.

    Uses ``$SCDESIGNER_DATA`` or ``~/.scdesigner_data`` when ``data_home`` is
    omitted. Existing cached files are reused without network access unless
    ``force=True``.
    """
    cache_parent = ensure_data_home(data_home) / "scjoint"
    cache_dir = cache_parent / SCJOINT_COMMIT
    missing = [
        name for name in SCJOINT_FILES if force or not (cache_dir / name).is_file()
    ]
    if not missing:
        return cache_dir

    cache_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".staging-", dir=cache_parent) as staging:
        for name in missing:
            url = f"{RAW_URL}/{SCJOINT_COMMIT}/{name}"
            request = urllib.request.Request(url, headers={"User-Agent": "scdesigner"})
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    content = response.read()
            except Exception as error:
                raise RuntimeError(f"Failed to download {url}: {error}") from error
            dest = Path(staging) / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content)

        for name in missing:
            target = cache_dir / name
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(Path(staging) / name, target)
    return cache_dir


def validate_source_dir(source_dir: str | os.PathLike) -> Path:
    """Check that ``source_dir`` exists and contains all required scJoint files."""
    source_dir = Path(source_dir)
    if not source_dir.is_dir():
        raise FileNotFoundError(f"scJoint source_dir {str(source_dir)!r} is not a directory.")
    missing = [name for name in SCJOINT_FILES if not (source_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"scJoint source_dir {str(source_dir)!r} is missing required file(s): "
            f"{', '.join(missing)}."
        )
    return source_dir


def resolve_source_dir(
    source_dir: str | os.PathLike | None = None,
    *,
    data_home: str | os.PathLike | None = None,
) -> Path:
    """Return a validated local ``source_dir``, or download the pinned commit."""
    if source_dir is not None:
        return validate_source_dir(source_dir)
    return download_scjoint(data_home=data_home)


def prepare_run_dir(source_dir: Path, run_dir: Path) -> None:
    """Copy the required scJoint files into ``run_dir`` and patch the copy."""
    for name in SCJOINT_FILES:
        destination = Path(run_dir) / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(source_dir) / name, destination)

    # ``stty size`` fails without a terminal (notebooks, subprocesses, CI).
    utils = Path(run_dir) / "util" / "utils.py"
    utils.write_text(
        utils.read_text(encoding="utf-8").replace(STTY_CALL, TERM_WIDTH_CALL),
        encoding="utf-8",
    )


def write_config(
    run_dir: Path,
    *,
    in_dir: Path,
    n_genes: int,
    n_types: int,
    batch_size: int,
    epochs_stage1: int,
    epochs_stage3: int,
    seed: int,
) -> None:
    """Write ``config.py`` for the temporary run directory."""
    in_dir = Path(in_dir).resolve()
    config = CONFIG_TEMPLATE.format(
        n_types=n_types,
        n_genes=n_genes,
        rna_path=repr(str(in_dir / "rna_matrix.npz")),
        rna_labels_path=repr(str(in_dir / "rna_labels.txt")),
        atac_path=repr(str(in_dir / "atac_matrix.npz")),
        batch_size=batch_size,
        epochs_stage1=epochs_stage1,
        epochs_stage3=epochs_stage3,
        n_dims=N_DIMS,
        seed=seed,
    )
    (Path(run_dir) / "config.py").write_text(config, encoding="utf-8")


def load_embeddings(path: Path, n_cells: int) -> np.ndarray:
    """Read one embedding table and verify its shape and finiteness."""
    if not path.is_file():
        raise RuntimeError(f"scJoint did not write {path.name}.")
    embeddings = np.loadtxt(path, ndmin=2)
    if embeddings.shape != (n_cells, N_DIMS):
        raise RuntimeError(
            f"{path.name} has shape {embeddings.shape}; expected {(n_cells, N_DIMS)}."
        )
    if not np.isfinite(embeddings).all():
        raise RuntimeError(f"{path.name} contains NaN or infinite values.")
    return embeddings


def run_scjoint(
    source_dir: str | os.PathLike,
    rna_matrix,
    atac_matrix,
    rna_labels,
    *,
    n_genes: int,
    n_types: int,
    batch_size: int = 32,
    epochs_stage1: int = 10,
    epochs_stage3: int = 10,
    seed: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Train scJoint on CPU in an isolated temporary directory."""
    rna_matrix = sparse.csr_matrix(rna_matrix)
    atac_matrix = sparse.csr_matrix(atac_matrix)

    with tempfile.TemporaryDirectory(prefix="scdesigner_scjoint_") as tmp:
        run_dir = Path(tmp) / "run"
        in_dir = Path(tmp) / "inputs"
        run_dir.mkdir()
        in_dir.mkdir()

        prepare_run_dir(Path(source_dir), run_dir)
        sparse.save_npz(in_dir / "rna_matrix.npz", rna_matrix)
        sparse.save_npz(in_dir / "atac_matrix.npz", atac_matrix)
        np.savetxt(in_dir / "rna_labels.txt", np.asarray(rna_labels), fmt="%d")
        write_config(
            run_dir, in_dir=in_dir, n_genes=n_genes, n_types=n_types,
            batch_size=batch_size, epochs_stage1=epochs_stage1,
            epochs_stage3=epochs_stage3, seed=seed,
        )

        try:
            subprocess.run(
                [sys.executable, "main.py"], cwd=run_dir, check=True,
                capture_output=True, text=True, errors="replace",
            )
        except subprocess.CalledProcessError as error:
            raise RuntimeError(
                f"scJoint failed with exit code {error.returncode}. "
                f"End of its stderr:\n{(error.stderr or '')[-4000:]}"
            ) from error

        output = run_dir / "output"
        rna = load_embeddings(output / "rna_matrix_embeddings.txt", rna_matrix.shape[0])
        atac = load_embeddings(output / "atac_matrix_embeddings.txt", atac_matrix.shape[0])
    return rna, atac
