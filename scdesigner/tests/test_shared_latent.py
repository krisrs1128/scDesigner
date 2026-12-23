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


@pytest.mark.parametrize(
    "build", [simulators.shared_latent, simulators.SharedLatentSimulator]
)
def test_constructor_preserves_components(build):
    models = components()
    fitted = models["rna"].parameters
    joint = build(models, coordinate_names=["z"], reference_cols=["tissue"])
    assert isinstance(joint, simulators.SharedLatentSimulator)
    assert joint.simulators == models and joint.simulators is not models
    assert joint.integrator is None
    assert joint.coordinate_names == ["z"]
    assert joint.reference_cols == ["tissue"]
    assert joint.coordinate_names_ is None
    assert joint.coordinates_ is None
    assert joint.reference_obs_ is None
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


def test_to_delegates():
    class Movable:
        device = None

        def to(self, device):
            self.device = device

    models = {"rna": Movable(), "atac": Movable()}
    joint = simulators.shared_latent(models)
    assert joint.to("cpu") is joint
    assert [model.device for model in models.values()] == ["cpu", "cpu"]


class FixedIntegrator:
    """Integrator exposing only ``fit_transform``."""

    def __init__(self, coordinates):
        self.coordinates = coordinates
        self.modalities = None

    def fit_transform(self, modalities):
        self.modalities = modalities
        return self.coordinates


class ModalityData:
    def __init__(self, modalities):
        self.mod = modalities


def training_data():
    """Unpaired modalities with different cell and feature counts.

    The cell ID ``shared`` appears in both, for two different cells.
    """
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
    """Coordinates in a different row order, with one extra cell."""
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
    joint = simulators.shared_latent(
        components() if models is None else models,
        integrator=FixedIntegrator(coordinate_tables()),
        **kwargs,
    )
    joint.fit(training_data())
    return joint


def test_fit_unpaired_modalities():
    data = training_data()
    originals = {name: adata.copy() for name, adata in data.mod.items()}
    models = components()
    integrator = FixedIntegrator(coordinate_tables())
    joint = simulators.shared_latent(models, integrator=integrator)
    joint.fit(data, batch_size=2, max_epochs=1)

    assert list(integrator.modalities) == ["rna", "atac"]
    assert joint.coordinate_names_ == ["latent_1", "latent_2"]
    for name, values in [("rna", [0.1, 0.2]), ("atac", [0.3, 0.4, 0.5])]:
        adata = data.mod[name]
        assert integrator.modalities[name] is adata
        fitted, kwargs = models[name].fit_calls[0]
        assert fitted is not adata
        assert fitted.obs_names.equals(adata.obs_names)
        assert fitted.obs["latent_1"].tolist() == values
        assert fitted.obs["tissue"].tolist() == adata.obs["tissue"].tolist()
        np.testing.assert_array_equal(fitted.X, adata.X)
        assert kwargs == {"batch_size": 2, "max_epochs": 1}
        assert joint.coordinates_[name].index.equals(adata.obs_names)
        assert list(joint.coordinates_[name].columns) == joint.coordinate_names_
        pd.testing.assert_frame_equal(adata.obs, originals[name].obs)
    # the integrator's own tables keep their names and order
    assert list(integrator.coordinates["rna"].columns) == ["PC1", "PC2"]
    assert integrator.coordinates["rna"].index[0] == "r2"


def test_fit_does_not_modify_views():
    data = training_data()
    parent = data.mod["atac"]
    data.mod["atac"] = parent[:]
    joint = simulators.shared_latent(
        components(), integrator=FixedIntegrator(coordinate_tables())
    )
    joint.fit(data)
    assert "latent_1" not in parent.obs
    assert "latent_1" not in data.mod["atac"].obs


def test_default_reference_obs():
    joint = fitted_joint()
    reference = joint.reference_obs_
    assert list(reference.columns) == [
        "latent_1", "latent_2", "tissue", "cell_type", "age", "source_modality"
    ]
    assert reference.index.tolist() == ["shared", "r2", "shared", "a2", "a3"]
    assert reference["source_modality"].tolist() == ["rna"] * 2 + ["atac"] * 3
    assert reference["latent_1"].tolist() == [0.1, 0.2, 0.3, 0.4, 0.5]
    assert reference["age"].tolist() == [10, 20, 30, 40, 50]
    assert isinstance(reference["cell_type"].dtype, pd.CategoricalDtype)
    assert reference["cell_type"].tolist() == ["B", "T", "NK", "B", "NK"]
    assert set(reference["cell_type"].cat.categories) == {"B", "T", "NK"}


def test_source_modality_obs_column_is_left_out_by_default():
    data = training_data()
    for adata in data.mod.values():
        adata.obs["source_modality"] = "earlier"
    joint = simulators.shared_latent(
        components(), integrator=FixedIntegrator(coordinate_tables())
    )
    joint.fit(data)
    assert joint.reference_obs_["source_modality"].unique().tolist() == ["rna", "atac"]
    assert data.mod["rna"].obs["source_modality"].tolist() == ["earlier"] * 2


def test_explicit_reference_cols():
    joint = fitted_joint(reference_cols=["age", "tissue"])
    assert list(joint.reference_obs_.columns) == [
        "latent_1", "latent_2", "age", "tissue", "source_modality"
    ]


def test_custom_coordinate_names():
    models = components()
    names = ["latent_1", "depth_axis"]
    joint = fitted_joint(models, coordinate_names=names)
    assert joint.coordinate_names_ == names
    assert list(joint.reference_obs_.columns[:2]) == names
    for name, model in models.items():
        assert list(joint.coordinates_[name].columns) == names
        assert set(names) <= set(model.fit_calls[0][0].obs.columns)


def assert_fit_fails(match, data=None, coordinates=None, **kwargs):
    """Invalid input raises before any component is fitted."""
    models = components()
    kwargs.setdefault(
        "integrator", FixedIntegrator(coordinates or coordinate_tables())
    )
    joint = simulators.shared_latent(models, **kwargs)
    with pytest.raises(ValueError, match=match):
        joint.fit(data or training_data())
    assert all(model.fit_calls == [] for model in models.values())
    assert joint.reference_obs_ is None


@pytest.mark.parametrize("integrator", [None, object()])
def test_fit_requires_integrator(integrator):
    assert_fit_fails("fit_transform", integrator=integrator)


@pytest.mark.parametrize(
    "change, match",
    [
        (lambda c: c.pop("atac"), "modality keys"),
        (lambda c: c.update(protein=c["rna"]), "modality keys"),
        (lambda c: c.update(rna=c["rna"].drop("shared")), "missing 1 cell"),
        (lambda c: c.update(rna=c["rna"].iloc[[0, 0, 1, 2]]), "duplicate index"),
        (lambda c: c.update(rna=c["rna"][["PC1"]]), "same coordinate columns"),
        (lambda c: c.update(rna=c["rna"][["PC2", "PC1"]]), "same coordinate columns"),
        (lambda c: c.update(atac=c["atac"][[]]), "at least one column"),
    ],
)
def test_fit_rejects_bad_coordinates(change, match):
    coordinates = coordinate_tables()
    change(coordinates)
    assert_fit_fails(match, coordinates=coordinates)


@pytest.mark.parametrize(
    "names, match",
    [
        (["z"], "length 1"),
        (["z", "z"], "unique"),
        ("ab", "not a string"),
        (["z", "source_modality"], "reserved"),
        (["z", "rna_only"], "already exist"),
    ],
)
def test_fit_rejects_bad_coordinate_names(names, match):
    assert_fit_fails(match, coordinate_names=names)


@pytest.mark.parametrize(
    "columns, match",
    [
        (["rna_only"], "missing from modality 'atac'"),
        (["latent_1"], "reserved"),
        (["source_modality"], "reserved"),
        (["age", "age"], "duplicates"),
        ("age", "not a string"),
    ],
)
def test_fit_rejects_bad_reference_cols(columns, match):
    assert_fit_fails(match, reference_cols=columns)


def test_fit_rejects_duplicate_obs_names():
    data = training_data()
    data.mod["rna"].obs_names = ["shared", "shared"]
    assert_fit_fails("duplicate obs_names", data=data)


def test_failed_refit_clears_reference():
    models = components()
    joint = fitted_joint(models)

    def fail(adata, **kwargs):
        raise RuntimeError("optimizer")

    models["atac"].fit = fail
    with pytest.raises(RuntimeError, match="optimizer"):
        joint.fit(training_data())
    with pytest.raises(ValueError, match="fit"):
        joint.sample_conditioning(1)


def test_sampling_new_cells_requires_fit():
    pytest.importorskip("mudata")
    joint = simulators.shared_latent(components())
    with pytest.raises(ValueError, match="fit"):
        joint.sample_conditioning(2)
    with pytest.raises(ValueError, match="fit"):
        joint.sample(n=2)


@pytest.mark.parametrize("n", [0, -1])
def test_sample_conditioning_rejects_bad_n(n):
    with pytest.raises(ValueError, match="positive integer"):
        fitted_joint().sample_conditioning(n)


def test_sample_requires_one_of_obs_or_n():
    joint = simulators.shared_latent(components())
    with pytest.raises(ValueError, match="Exactly one"):
        joint.sample()
    with pytest.raises(ValueError, match="Exactly one"):
        joint.sample(obs=conditioning(), n=2)


def test_sample_conditioning_bootstraps_rows():
    joint = fitted_joint()
    reference = joint.reference_obs_.copy()
    n = 5000
    sampled = joint.sample_conditioning(np.int64(n), random_state=0)
    assert sampled.index.tolist() == [f"synthetic:{i}" for i in range(n)]
    assert list(sampled.columns) == list(reference.columns)
    assert sampled.dtypes.equals(reference.dtypes)

    # every row is a whole reference row, each drawn about equally often
    rows = sampled.drop_duplicates()
    assert len(rows) == len(reference)
    assert len(rows.merge(reference)) == len(reference)
    frequencies = sampled["latent_1"].value_counts(normalize=True)
    np.testing.assert_allclose(frequencies.to_numpy(), 0.2, atol=0.02)

    pd.testing.assert_frame_equal(
        sampled, joint.sample_conditioning(n, random_state=0)
    )
    assert not sampled.equals(joint.sample_conditioning(n, random_state=1))
    sampled.iloc[0, 0] = -1.0
    pd.testing.assert_frame_equal(joint.reference_obs_, reference)


def test_sample_new_cells_are_paired():
    pytest.importorskip("mudata")
    models = components()
    joint = fitted_joint(models)
    result = joint.sample(n=4, random_state=3, batch_size=2)
    expected = joint.sample_conditioning(4, random_state=3)
    pd.testing.assert_frame_equal(result.obs, expected)
    assert result.obs_names.tolist() == expected.index.tolist()
    for name, model in models.items():
        assert result.mod[name].obs_names.equals(expected.index)
        passed_obs, kwargs = model.sample_calls[0]
        pd.testing.assert_frame_equal(passed_obs, expected)
        assert kwargs == {"batch_size": 2}


def test_in_place_edits_do_not_leak_between_modalities():
    pytest.importorskip("mudata")

    class Mutating(RecordingSimulator):
        def sample(self, obs, **kwargs):
            result = super().sample(obs, **kwargs)
            obs["latent_1"] = 0.0
            return result

    models = {"rna": Mutating("gene"), "atac": RecordingSimulator("peak")}
    obs = conditioning()
    result = simulators.shared_latent(models).sample(obs=obs)
    pd.testing.assert_frame_equal(obs, conditioning())
    pd.testing.assert_frame_equal(result.obs, conditioning())
    np.testing.assert_array_equal(result.mod["atac"].X, [[0.8], [-0.2]])


def test_end_to_end_with_scd3_components():
    mudata = pytest.importorskip("mudata")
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
                name: pd.DataFrame(
                    {"mean": adata.X.mean(axis=1)}, index=adata.obs_names
                )
                for name, adata in modalities.items()
            }

    data = mudata.MuData(
        {
            "rna": modality(rng.poisson(3, (40, 3)), "r", ["A", "B"]),
            "atac": modality(rng.binomial(1, 0.5, (30, 4)), "a", ["B", "A"]),
        }
    )
    formula = "~ latent_1 + cell_type"
    joint = simulators.shared_latent(
        {
            "rna": simulators.NegBinCopula(
                mean_formula=formula, copula_formula="~ 1"
            ),
            "atac": simulators.BernoulliCopula(
                mean_formula=formula, copula_formula="~ 1"
            ),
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
    # training cells can be revisited, even though the reference is unpaired
    assert joint.sample(obs=joint.reference_obs_)["rna"].n_obs == 70
    assert set(joint.predict(result.obs)) == {"rna", "atac"}
