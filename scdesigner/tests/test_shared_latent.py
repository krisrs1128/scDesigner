"""Shared-latent composition, independent of integration backends."""

import mudata
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from scdesigner import simulators


class RecordingSimulator:
    def __init__(self, feature):
        self.feature = feature
        self.fit_calls = []
        self.sample_calls = []
        self.predict_calls = []

    def fit(self, adata, **kwargs):
        self.fit_calls.append((adata, kwargs))

    def sample(self, obs, **kwargs):
        self.sample_calls.append((obs.copy(), kwargs))
        return AnnData(
            X=obs[["latent_1"]].to_numpy().copy(),
            obs=obs.copy(),
            var=pd.DataFrame(index=[self.feature]),
        )

    def predict(self, obs, **kwargs):
        self.predict_calls.append((obs.copy(), kwargs))
        return {"mean": obs[["latent_1"]].to_numpy().copy()}


class FixedIntegrator:
    """Integrator exposing only ``fit_transform``."""

    def __init__(self, coordinates):
        self.coordinates = coordinates

    def fit_transform(self, modalities):
        return self.coordinates


class ModalityData:
    def __init__(self, modalities):
        self.mod = modalities


def components():
    return {"rna": RecordingSimulator("gene"), "atac": RecordingSimulator("peak")}


def conditioning():
    return pd.DataFrame(
        {"latent_1": [0.8, -0.2], "tissue": pd.Categorical(["lung", "brain"])},
        index=pd.Index(["new2", "new1"], name="cell"),
    )


def training_data():
    """Unpaired modalities with differing cell/feature counts and a shared ID."""
    rna = AnnData(
        X=np.array([[1.0, 2.0], [3.0, 4.0]]),
        obs=pd.DataFrame(
            {
                "tissue": ["lung", "brain"],
                "cell_type": pd.Categorical(["B", "T"]),
                "rna_only": [1, 2],
                "age": [10, 20],
            },
            index=["shared", "r2"],
        ),
        var=pd.DataFrame(index=["g1", "g2"]),
    )
    atac = AnnData(
        X=np.array([[0.0], [1.0], [1.0]]),
        obs=pd.DataFrame(
            {
                "age": [30, 40, 50],
                "cell_type": pd.Categorical(["NK", "B", "NK"]),
                "tissue": ["brain", "lung", "brain"],
            },
            index=["shared", "a2", "a3"],
        ),
        var=pd.DataFrame(index=["peak"]),
    )
    return ModalityData({"rna": rna, "atac": atac})


def coordinate_tables():
    return {
        "atac": pd.DataFrame(
            {"PC1": [0.5, 0.4, 0.3], "PC2": [5.0, 4.0, 3.0]},
            index=["a3", "a2", "shared"],
        ),
        "rna": pd.DataFrame(
            {"PC1": [0.2, 0.9, 0.1], "PC2": [2.0, 9.0, 1.0]},
            index=["r2", "unused", "shared"],
        ),
    }


def fitted_joint(models=None, **kwargs):
    joint = simulators.SharedLatentSimulator(
        components() if models is None else models,
        integrator=FixedIntegrator(coordinate_tables()),
        **kwargs,
    )
    joint.fit(training_data())
    return joint


def test_explicit_obs_sampling():
    models = components()
    obs = conditioning()
    result = simulators.SharedLatentSimulator(models).sample(obs=obs, batch_size=1)
    assert isinstance(result, mudata.MuData)
    assert list(result.mod) == ["rna", "atac"]
    pd.testing.assert_frame_equal(result.obs, obs)
    for name, feature in [("rna", "gene"), ("atac", "peak")]:
        pd.testing.assert_frame_equal(result.mod[name].obs, obs)
        np.testing.assert_array_equal(result.mod[name].X, [[0.8], [-0.2]])
        assert result.mod[name].var_names.tolist() == [feature]
        passed_obs, kwargs = models[name].sample_calls[0]
        pd.testing.assert_frame_equal(passed_obs, obs)
        assert kwargs == {"batch_size": 1}


def test_fit_unpaired_modalities():
    data = training_data()
    originals = {name: adata.copy() for name, adata in data.mod.items()}
    models = components()
    integrator = FixedIntegrator(coordinate_tables())
    joint = simulators.SharedLatentSimulator(models, integrator=integrator)
    joint.fit(data, batch_size=2, max_epochs=1)

    assert joint.coordinate_names_ == ["latent_1", "latent_2"]
    for name, values in [("rna", [0.1, 0.2]), ("atac", [0.3, 0.4, 0.5])]:
        adata = data.mod[name]
        fitted, kwargs = models[name].fit_calls[0]
        assert fitted.obs_names.equals(adata.obs_names)
        assert fitted.obs["latent_1"].tolist() == values
        np.testing.assert_array_equal(fitted.X, adata.X)
        assert kwargs == {"batch_size": 2, "max_epochs": 1}
        assert joint.coordinates_[name].index.equals(adata.obs_names)
        pd.testing.assert_frame_equal(adata.obs, originals[name].obs)
    assert list(integrator.coordinates["rna"].columns) == ["PC1", "PC2"]


def test_fit_does_not_modify_views():
    data = training_data()
    parent = data.mod["atac"]
    data.mod["atac"] = parent[:]
    simulators.SharedLatentSimulator(
        components(), integrator=FixedIntegrator(coordinate_tables())
    ).fit(data)
    assert "latent_1" not in parent.obs
    assert "latent_1" not in data.mod["atac"].obs


def test_default_reference_obs_and_categorical_union():
    data = training_data()
    for adata in data.mod.values():
        adata.obs["source_modality"] = "earlier"
    joint = simulators.SharedLatentSimulator(
        components(), integrator=FixedIntegrator(coordinate_tables())
    )
    joint.fit(data)

    reference = joint.reference_obs_
    assert list(reference.columns) == [
        "latent_1", "latent_2", "tissue", "cell_type", "age", "source_modality"
    ]
    assert reference.index.tolist() == ["shared", "r2", "shared", "a2", "a3"]
    assert reference["source_modality"].tolist() == ["rna"] * 2 + ["atac"] * 3
    assert isinstance(reference["cell_type"].dtype, pd.CategoricalDtype)
    assert set(reference["cell_type"].cat.categories) == {"B", "T", "NK"}
    assert data.mod["rna"].obs["source_modality"].tolist() == ["earlier"] * 2


def test_explicit_reference_cols_and_custom_coordinate_names():
    models = components()
    names = ["latent_1", "depth_axis"]
    joint = fitted_joint(models, coordinate_names=names, reference_cols=["age", "tissue"])
    assert joint.coordinate_names_ == names
    assert list(joint.reference_obs_.columns) == [*names, "age", "tissue", "source_modality"]
    for name, model in models.items():
        assert list(joint.coordinates_[name].columns) == names
        assert set(names) <= set(model.fit_calls[0][0].obs.columns)


@pytest.mark.parametrize(
    "setup",
    [
        lambda c, d: c.update(rna=c["rna"].drop("shared")) or {},
        lambda c, d: c.update(rna=c["rna"].iloc[[0, 0, 1, 2]]) or {},
        lambda c, d: {"coordinate_names": ["z", "rna_only"]},
        lambda c, d: {"reference_cols": ["rna_only"]},
        lambda c, d: setattr(d.mod["rna"], "obs_names", ["shared", "shared"]) or {},
    ],
)
def test_fit_rejects_invalid_inputs_before_fitting(setup):
    data = training_data()
    coordinates = coordinate_tables()
    kwargs = {"integrator": FixedIntegrator(coordinates)}
    kwargs.update(setup(coordinates, data))
    models = components()
    joint = simulators.SharedLatentSimulator(models, **kwargs)
    with pytest.raises(ValueError):
        joint.fit(data)
    assert all(model.fit_calls == [] for model in models.values())
    assert joint.reference_obs_ is None


def test_failed_refit_clears_reference():
    models = components()
    joint = fitted_joint(models)

    def fail(adata, **kwargs):
        raise RuntimeError("optimizer")

    models["atac"].fit = fail
    with pytest.raises(RuntimeError):
        joint.fit(training_data())
    with pytest.raises(ValueError):
        joint.sample_conditioning(1)


def test_sample_conditioning_bootstraps_whole_rows():
    joint = fitted_joint()
    reference = joint.reference_obs_.copy()
    sampled = joint.sample_conditioning(50, random_state=0)
    assert sampled.index.tolist() == [f"synthetic:{i}" for i in range(50)]
    assert list(sampled.columns) == list(reference.columns)
    assert sampled.dtypes.equals(reference.dtypes)
    assert len(sampled.drop_duplicates().merge(reference)) == len(sampled.drop_duplicates())
    pd.testing.assert_frame_equal(sampled, joint.sample_conditioning(50, random_state=0))
    assert not sampled.equals(joint.sample_conditioning(50, random_state=1))
    sampled.iloc[0, 0] = -1.0
    pd.testing.assert_frame_equal(joint.reference_obs_, reference)


def test_sample_new_cells_are_paired_and_isolated():
    class Mutating(RecordingSimulator):
        def sample(self, obs, **kwargs):
            result = super().sample(obs, **kwargs)
            obs["latent_1"] = 0.0
            return result

    models = {"rna": Mutating("gene"), "atac": RecordingSimulator("peak")}
    joint = fitted_joint(models)
    result = joint.sample(n=4, random_state=3, batch_size=2)
    expected = joint.sample_conditioning(4, random_state=3)
    pd.testing.assert_frame_equal(result.obs, expected)
    for name, model in models.items():
        assert result.mod[name].obs_names.equals(expected.index)
        passed_obs, kwargs = model.sample_calls[0]
        pd.testing.assert_frame_equal(passed_obs, expected)
        assert kwargs == {"batch_size": 2}


def test_end_to_end_with_scd3_components():
    rng = np.random.default_rng(0)

    def modality(x, prefix, cell_types):
        n_obs, n_vars = x.shape
        return AnnData(
            X=x.astype(np.float32),
            obs=pd.DataFrame(
                {"cell_type": pd.Categorical(np.resize(cell_types, n_obs))},
                index=[f"{prefix}{i}" for i in range(n_obs)],
            ),
            var=pd.DataFrame(index=[f"{prefix}_feature{i}" for i in range(n_vars)]),
        )

    class MeanIntegrator:
        def fit_transform(self, modalities):
            return {
                name: pd.DataFrame({"mean": adata.X.mean(axis=1)}, index=adata.obs_names)
                for name, adata in modalities.items()
            }

    data = mudata.MuData(
        {
            "rna": modality(rng.poisson(3, (40, 3)), "r", ["A", "B"]),
            "atac": modality(rng.binomial(1, 0.5, (30, 4)), "a", ["B", "A"]),
        }
    )
    formula = "~ latent_1 + cell_type"
    joint = simulators.SharedLatentSimulator(
        {
            "rna": simulators.NegBinCopula(mean_formula=formula, copula_formula="~ 1"),
            "atac": simulators.BernoulliCopula(mean_formula=formula, copula_formula="~ 1"),
        },
        integrator=MeanIntegrator(),
    ).to("cpu")
    joint.fit(data, max_epochs=1, batch_size=16)

    result = joint.sample(n=6, random_state=0)
    assert result["rna"].shape == (6, 3)
    assert result["atac"].shape == (6, 4)
    for name in ["rna", "atac"]:
        assert result[name].obs_names.equals(result.obs_names)
        assert np.isfinite(result[name].X).all()
    assert set(np.unique(result["atac"].X)) <= {0, 1}
    assert joint.sample(obs=joint.reference_obs_)["rna"].n_obs == 70
    assert set(joint.predict(result.obs)) == {"rna", "atac"}
