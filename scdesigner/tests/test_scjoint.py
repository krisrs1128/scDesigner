"""The scJoint integrator, with training replaced by fixed embeddings."""

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy import sparse
from sklearn.decomposition import PCA

from scdesigner.integrators import ScJointIntegrator, scjoint


@pytest.fixture
def training(monkeypatch):
    """Record inputs passed to scJoint and return fixed-shape embeddings."""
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
        pd.testing.assert_frame_equal(integrator.coordinates_[key], result[key])
    assert (training["n_genes"], training["n_types"]) == (3, 3)
    assert len(set(training["labels"])) == 3


def test_custom_keys_and_settings(training):
    rna = make_adata(["a", "b"], 30, "r")
    rna.obs["annotation"] = pd.Categorical(["x", "y"] * 15, categories=["y", "x", "unused"])
    data = {"ATAC": make_adata(["b", "a"], 8, "a"), "RNA": rna}
    integrator = ScJointIntegrator(
        rna_key="RNA", atac_key="ATAC", label_key="annotation",
        batch_size=8, epochs_stage1=2, epochs_stage3=3, random_state=7,
    )
    result = integrator.fit_transform(data)
    assert set(result) == set(integrator.embeddings_) == {"RNA", "ATAC"}
    assert len(result["RNA"]) == 30 and len(result["ATAC"]) == 8
    assert training["n_types"] == 2
    assert (
        training["batch_size"],
        training["epochs_stage1"],
        training["epochs_stage3"],
        training["seed"],
    ) == (8, 2, 3, 7)


@pytest.mark.parametrize("n_components", [2, 5])
def test_pooled_pca(training, n_components):
    integrator = ScJointIntegrator(n_components=n_components)
    result = integrator.fit_transform(modalities())
    pooled = np.concatenate(training["embeddings"])
    expected = PCA(n_components=n_components, svd_solver="full").fit_transform(pooled)
    np.testing.assert_allclose(result["rna"], expected[:40])
    np.testing.assert_allclose(result["atac"], expected[40:])


def test_native_embeddings(training):
    integrator = ScJointIntegrator(n_components=None)
    result = integrator.fit_transform(modalities())
    assert integrator.pca_ is None
    for key, embeddings in zip(["rna", "atac"], training["embeddings"]):
        np.testing.assert_array_equal(result[key], embeddings)
        np.testing.assert_array_equal(integrator.embeddings_[key], embeddings)
        assert result[key].shape[1] == 64


@pytest.mark.parametrize("convert, dtype", [(np.asarray, np.float32), (sparse.csr_matrix, np.int64)])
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


@pytest.mark.parametrize("value, convert", [(np.nan, np.asarray), (np.inf, sparse.csr_matrix)])
def test_nonfinite_values_rejected(training, value, convert):
    data = modalities()
    X = data["rna"].X.astype(float)
    X[0, 1] = value
    data["rna"].X = convert(X)
    with pytest.raises(ValueError):
        ScJointIntegrator().fit_transform(data)
    assert not training


def test_invalid_modalities_rejected(training):
    changes = [
        lambda d: d.pop("atac"),
        lambda d: d.update(protein=d["atac"]),
        lambda d: setattr(d["atac"], "var_names", ["g1", "g1", "g2", "g3", "g4"]),
        lambda d: setattr(d["atac"], "var_names", [f"p{i}" for i in range(5)]),
        lambda d: d["rna"].obs.drop(columns=["cell_type"], inplace=True),
        lambda d: d["rna"].obs.__setitem__("cell_type", [None] * d["rna"].n_obs),
        lambda d: d.update(atac=d["atac"][:0]),
    ]
    for change in changes:
        data = modalities()
        change(data)
        with pytest.raises(ValueError):
            ScJointIntegrator().fit_transform(data)
    assert not training


@pytest.mark.parametrize(
    "n_rna, n_atac, settings",
    [
        (29, 35, {}),
        (40, 1, {"epochs_stage1": 0, "epochs_stage3": 0}),
        (40, 31, {}),
        (33, 64, {}),
    ],
)
def test_invalid_cell_counts(training, n_rna, n_atac, settings):
    with pytest.raises(ValueError):
        ScJointIntegrator(**settings).fit_transform(modalities(n_rna, n_atac))
    assert not training
