"""Shared-latent composition, independent of integration backends."""

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from scdesigner import simulators


class RecordingSimulator:
    def __init__(self, feature):
        self.feature = feature
        self.parameters = {"fitted": True}
        self.fit_calls = []
        self.sample_calls = []
        self.predict_calls = []

    def fit(self, adata, **kwargs):
        self.fit_calls.append((adata, kwargs))
        self.parameters = {"feature": self.feature}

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


def components():
    return {"rna": RecordingSimulator("gene"), "atac": RecordingSimulator("peak")}


def conditioning():
    return pd.DataFrame(
        {"latent_1": [0.8, -0.2], "tissue": pd.Categorical(["lung", "brain"])},
        index=pd.Index(["new2", "new1"], name="cell"),
    )


def test_constructor_preserves_components():
    models = components()
    fitted = models["rna"].parameters
    joint = simulators.shared_latent(models)
    assert isinstance(joint, simulators.SharedLatentSimulator)
    for name, model in models.items():
        assert joint.simulators[name] is model
        assert model.fit_calls == []
    assert joint.simulators["rna"].parameters is fitted
    with pytest.raises(AttributeError, match="modality's simulators"):
        _ = joint.parameters


def test_explicit_obs_sampling():
    mu = pytest.importorskip("mudata")
    models = components()
    obs = conditioning()
    result = simulators.shared_latent(models).sample(obs=obs, batch_size=1)
    assert isinstance(result, mu.MuData)
    assert list(result.mod) == ["rna", "atac"]
    pd.testing.assert_frame_equal(result.obs, obs)
    for name, feature in [("rna", "gene"), ("atac", "peak")]:
        pd.testing.assert_frame_equal(result.mod[name].obs, obs)
        np.testing.assert_array_equal(result.mod[name].X, [[0.8], [-0.2]])
        assert result.mod[name].var_names.tolist() == [feature]
        passed_obs, kwargs = models[name].sample_calls[0]
        pd.testing.assert_frame_equal(passed_obs, obs)
        assert kwargs == {"batch_size": 1}


def test_predict_delegates():
    models = components()
    obs = conditioning()
    result = simulators.shared_latent(models).predict(obs, batch_size=1)
    assert list(result) == ["rna", "atac"]
    for name in models:
        np.testing.assert_array_equal(result[name]["mean"], [[0.8], [-0.2]])
        passed_obs, kwargs = models[name].predict_calls[0]
        pd.testing.assert_frame_equal(passed_obs, obs)
        assert kwargs == {"batch_size": 1}


class FixedIntegrator:
    def __init__(self, coordinates):
        self.coordinates = coordinates
        self.modalities = None

    def fit_transform(self, modalities):
        self.modalities = modalities
        return self.coordinates

    def sample(self, n, random_state=None):
        return pd.DataFrame({"latent_1": np.arange(n)})


class ModalityData:
    def __init__(self, modalities):
        self.mod = modalities


def training_data():
    rna = AnnData(
        X=np.array([[1.0], [2.0]]),
        obs=pd.DataFrame({"tissue": ["lung", "brain"]}, index=["r1", "r2"]),
        var=pd.DataFrame(index=["gene"]),
    )
    atac = AnnData(
        X=np.array([[0.0], [1.0], [1.0]]),
        obs=pd.DataFrame({"tissue": ["brain", "lung", "brain"]}, index=["a1", "a2", "a3"]),
        var=pd.DataFrame(index=["peak"]),
    )
    return ModalityData({"rna": rna, "atac": atac})


def aligned_coordinates():
    return {
        "rna": pd.DataFrame({"PC1": [0.2, 0.1]}, index=["r2", "r1"]),
        "atac": pd.DataFrame({"PC1": [0.5, 0.4, 0.3]}, index=["a3", "a2", "a1"]),
    }


def test_fit_unpaired_modalities():
    data = training_data()
    models = components()
    integrator = FixedIntegrator(aligned_coordinates())
    joint = simulators.shared_latent(models, integrator=integrator)
    joint.fit(data, batch_size=2, max_epochs=1)
    for name, model in models.items():
        assert model.parameters == {"feature": model.feature}
    assert list(integrator.modalities) == ["rna", "atac"]
    for name, values in [("rna", [0.1, 0.2]), ("atac", [0.3, 0.4, 0.5])]:
        assert integrator.modalities[name] is data.mod[name]
        fitted, kwargs = models[name].fit_calls[0]
        assert fitted.obs_names.tolist() == data.mod[name].obs_names.tolist()
        assert fitted.obs["latent_1"].tolist() == values
        assert fitted.obs["tissue"].tolist() == data.mod[name].obs["tissue"].tolist()
        np.testing.assert_array_equal(fitted.X, data.mod[name].X)
        assert kwargs == {"batch_size": 2, "max_epochs": 1}
        assert joint.coordinates_[name].index.equals(data.mod[name].obs_names)
        assert list(joint.coordinates_[name].columns) == ["latent_1"]


def test_sample_conditioning_uses_public_coordinate_names():
    joint = simulators.shared_latent(
        components(), integrator=FixedIntegrator(aligned_coordinates())
    )
    joint.fit(training_data())
    sampled = joint.sample_conditioning(2)
    assert list(sampled.columns) == ["latent_1"]


def test_custom_coordinate_names():
    data = training_data()
    models = components()
    joint = simulators.shared_latent(
        models,
        integrator=FixedIntegrator(aligned_coordinates()),
        coordinate_names=["shared_axis"],
    )
    joint.fit(data)
    assert "shared_axis" in models["rna"].fit_calls[0][0].obs
