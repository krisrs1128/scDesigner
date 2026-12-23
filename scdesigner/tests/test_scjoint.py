"""The scJoint integrator, with training replaced by fixed embeddings."""

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy import sparse
from sklearn.decomposition import PCA

from scdesigner.integrators import Integrator, ScJointIntegrator
from scdesigner.integrators import scjoint


@pytest.fixture
def training(monkeypatch):
    """Record the inputs to scJoint and return random embeddings."""
    record = {}

    def run_scjoint(source_dir, rna, atac, labels, **kwargs):
        rng = np.random.default_rng(0)
        record.update(rna=rna, atac=atac, labels=labels, source_dir=source_dir, **kwargs)
        record["embeddings"] = (
            rng.normal(size=(rna.shape[0], 64)),
            rng.normal(size=(atac.shape[0], 64)),
        )
        return record["embeddings"]

    monkeypatch.setattr(scjoint, "run_scjoint", run_scjoint)
    monkeypatch.setattr(scjoint, "resolve_source_dir", lambda source_dir: "source")
    return record


def make_adata(genes, n_obs, prefix, X=None, labels=False):
    if X is None:
        X = np.random.default_rng(len(prefix)).poisson(1.0, (n_obs, len(genes)))
    obs = pd.DataFrame(index=[f"{prefix}{i}" for i in range(n_obs)])
    if labels:
        obs["cell_type"] = [["T", "B", "NK"][i % 3] for i in range(n_obs)]
    return AnnData(X=X, obs=obs, var=pd.DataFrame(index=genes))


def modalities(n_rna=40, n_atac=35):
    return {
        "rna": make_adata(["g3", "g1", "g2", "rna_only"], n_rna, "r", labels=True),
        "atac": make_adata(["g2", "peak", "g3", "g1", "g9"], n_atac, "a"),
    }


def test_protocol_and_no_sampling():
    integrator = ScJointIntegrator()
    assert isinstance(integrator, Integrator)
    assert not hasattr(integrator, "sample")
    assert not hasattr(integrator, "reference_obs_")


def test_inputs_and_outputs(training):
    data = modalities()
    originals = {key: adata.copy() for key, adata in data.items()}
    integrator = ScJointIntegrator()
    result = integrator.fit_transform(data)

    assert integrator.genes_ == ["g1", "g2", "g3"]
    for key in data:
        np.testing.assert_array_equal(
            training[key].toarray(), originals[key][:, integrator.genes_].X > 0
        )
        assert training[key].dtype == np.int8
        np.testing.assert_array_equal(data[key].X, originals[key].X)
        assert list(data[key].var_names) == list(originals[key].var_names)
        pd.testing.assert_frame_equal(data[key].obs, originals[key].obs)
        assert list(result[key].index) == list(data[key].obs_names)
        assert list(result[key].columns) == ["latent_1", "latent_2"]
    # B, NK, T sorted
    np.testing.assert_array_equal(training["labels"][:3], [2, 0, 1])
    assert (training["n_genes"], training["n_types"]) == (3, 3)
    assert integrator.coordinates_ is result
    assert not hasattr(integrator, "reference_obs_")


def test_custom_keys_and_settings(training):
    rna = make_adata(["a", "b"], 30, "r")
    rna.obs["annotation"] = pd.Categorical(["x", "y"] * 15, categories=["y", "x", "unused"])
    data = {"ATAC": make_adata(["b", "a"], 8, "a"), "RNA": rna}
    integrator = ScJointIntegrator(
        rna_key="RNA", atac_key="ATAC", label_key="annotation", batch_size=8,
        epochs_stage1=2, epochs_stage3=3, random_state=7,
    )
    result = integrator.fit_transform(data)
    assert set(result) == set(integrator.embeddings_) == {"RNA", "ATAC"}
    assert len(result["RNA"]) == 30 and len(result["ATAC"]) == 8
    assert training["n_types"] == 2
    settings = ["batch_size", "epochs_stage1", "epochs_stage3", "seed"]
    assert [training[name] for name in settings] == [8, 2, 3, 7]


@pytest.mark.parametrize("n_components", [2, 5, 64])
def test_pooled_pca(training, n_components):
    data = modalities()
    integrator = ScJointIntegrator(n_components=n_components)
    result = integrator.fit_transform(data)
    pooled = np.concatenate(training["embeddings"])
    expected = PCA(n_components=n_components, svd_solver="full").fit_transform(pooled)
    np.testing.assert_allclose(result["rna"], expected[:40])
    np.testing.assert_allclose(result["atac"], expected[40:])
    assert list(result["rna"].columns) == [f"latent_{i + 1}" for i in range(n_components)]


def test_native_embeddings(training):
    integrator = ScJointIntegrator(n_components=None)
    result = integrator.fit_transform(modalities())
    assert integrator.pca_ is None
    for key, embeddings in zip(["rna", "atac"], training["embeddings"]):
        np.testing.assert_array_equal(result[key], embeddings)
        np.testing.assert_array_equal(integrator.embeddings_[key], embeddings)
        assert result[key].columns[-1] == "latent_64"


@pytest.mark.parametrize("convert", [np.asarray, sparse.csr_matrix, sparse.csc_matrix])
@pytest.mark.parametrize("dtype", [np.float32, np.int64])
def test_binarization(training, convert, dtype):
    X = np.array([[-2, 0, 3]] * 35).astype(dtype)
    if dtype == np.float32:
        X[:, 2] = 0.25
    data = {
        "rna": make_adata(["a", "b", "c"], 35, "r", X=convert(X), labels=True),
        "atac": make_adata(["a", "b", "c"], 35, "a", X=convert(X)),
    }
    ScJointIntegrator().fit_transform(data)
    for key in data:
        np.testing.assert_array_equal(training[key].toarray(), [[0, 0, 1]] * 35)
    assert data["rna"].X.dtype == dtype


def set_value(data, key, value, convert):
    X = data[key].X.astype(float)
    X[0, list(data[key].var_names).index("g1")] = value
    data[key].X = convert(X)


@pytest.mark.parametrize("key", ["rna", "atac"])
@pytest.mark.parametrize("value", [np.nan, np.inf])
@pytest.mark.parametrize("convert", [np.asarray, sparse.csr_matrix])
def test_nonfinite_values(training, key, value, convert):
    data = modalities()
    set_value(data, key, value, convert)
    with pytest.raises(ValueError, match="NaN or infinite"):
        ScJointIntegrator().fit_transform(data)
    assert not training


def drop_atac(data):
    del data["atac"]


def add_protein(data):
    data["protein"] = data["atac"]


def duplicate_genes(data):
    data["atac"].var_names = ["g1", "g1", "g2", "g3", "g4"]


def disjoint_genes(data):
    data["atac"].var_names = [f"p{i}" for i in range(5)]


def drop_labels(data):
    del data["rna"].obs["cell_type"]


def missing_label(data):
    data["rna"].obs.loc["r0", "cell_type"] = None


def empty_atac(data):
    data["atac"] = data["atac"][:0]


@pytest.mark.parametrize(
    "change, message",
    [
        (drop_atac, "exactly the keys"),
        (add_protein, "exactly the keys"),
        (duplicate_genes, "duplicate var_names, for example g1"),
        (disjoint_genes, "in common"),
        (drop_labels, "no obs column"),
        (missing_label, "missing values"),
        (empty_atac, "no cells"),
    ],
)
def test_invalid_inputs(training, change, message):
    data = modalities()
    change(data)
    with pytest.raises(ValueError, match=message):
        ScJointIntegrator().fit_transform(data)
    assert not training


@pytest.mark.parametrize(
    "n_rna, n_atac, settings, message",
    [
        (29, 35, {}, "30 neighbors"),
        (40, 1, {"epochs_stage1": 0, "epochs_stage3": 0}, "at least 2 ATAC"),
        (40, 31, {}, "skip training"),
        (33, 64, {}, "single RNA cell"),
    ],
)
def test_cell_counts(training, n_rna, n_atac, settings, message):
    with pytest.raises(ValueError, match=message):
        ScJointIntegrator(**settings).fit_transform(modalities(n_rna, n_atac))
    assert not training


@pytest.mark.parametrize(
    "n_rna, n_atac, settings",
    [
        (30, 32, {}),
        (33, 32, {}),  # the single-cell RNA batch is never reached
        (30, 2, {"epochs_stage1": 0, "epochs_stage3": 0}),
    ],
)
def test_boundary_cell_counts(training, n_rna, n_atac, settings):
    ScJointIntegrator(**settings).fit_transform(modalities(n_rna, n_atac))
    assert training


def test_more_components_than_cells(training):
    integrator = ScJointIntegrator(n_components=33, epochs_stage1=0, epochs_stage3=0)
    with pytest.raises(ValueError, match="n_components=33 exceeds"):
        integrator.fit_transform(modalities(30, 2))
    assert not training


@pytest.mark.parametrize(
    "settings",
    [
        {"n_components": 0}, {"n_components": -1}, {"n_components": 65},
        {"batch_size": 0}, {"batch_size": -4}, {"batch_size": 1},
        {"epochs_stage1": -1}, {"epochs_stage3": -1},
        {"random_state": -1}, {"rna_key": "x", "atac_key": "x"},
    ],
)
def test_invalid_settings(settings):
    with pytest.raises(ValueError):
        ScJointIntegrator(**settings)
