"""Create multimodal simulators by conditioning on shared embeddings"""
import copy
from collections.abc import Mapping

import numpy as np
import pandas as pd
from mudata import MuData

from ..base.simulator import Simulator


def validate_modalities(modalities):
    """Cell IDs must be unique within a modality to match coordinates."""
    for name, adata in modalities.items():
        if not adata.obs_names.is_unique:
            raise ValueError(
                f"Modality {name!r} has duplicate obs_names; call "
                "obs_names_make_unique() before fitting."
            )


def align_coordinates(coordinates, modalities):
    """Validate integrator output keys/index/columns and align to cell order."""
    if not isinstance(coordinates, Mapping) or set(coordinates) != set(modalities):
        raise ValueError(
            "integrator.fit_transform() must return a mapping with exactly the "
            f"modality keys {list(modalities)}."
        )

    aligned, columns = {}, None
    for name, adata in modalities.items():
        table = coordinates[name]
        if table.shape[1] == 0 or not table.columns.is_unique:
            raise ValueError(
                f"Coordinates for {name!r} need at least one column, without "
                "duplicate column names."
            )
        if columns is None:
            columns = list(table.columns)
        elif list(table.columns) != columns:
            raise ValueError(
                "All modalities must have the same coordinate columns in the same "
                f"order; {name!r} has {list(table.columns)}, expected {columns}."
            )
        if not table.index.is_unique:
            raise ValueError(f"Coordinates for {name!r} have duplicate index entries.")
        missing = adata.obs_names.difference(table.index)
        if len(missing) > 0:
            raise ValueError(
                f"Coordinates for {name!r} are missing {len(missing)} cell(s), "
                f"e.g. {list(missing[:3])}."
            )
        aligned[name] = table.loc[adata.obs_names]
    return aligned


def rename_coordinates(coordinates, coordinate_names=None):
    """Rename coordinates from the integration

    By default we use the names ``latent_1``, ``latent_2``, ... so that we know
    how to write formulas in advance of the integration. The names can be
    customized with ``coordinate_names``.
    """
    n_coordinates = next(iter(coordinates.values())).shape[1]
    if coordinate_names is None:
        public_names = [f"latent_{i}" for i in range(1, n_coordinates + 1)]
    elif isinstance(coordinate_names, str):
        raise ValueError("coordinate_names must be a sequence of names, not a string.")
    else:
        public_names = list(coordinate_names)

    if len(public_names) != n_coordinates:
        raise ValueError(
            f"coordinate_names has length {len(public_names)}, but the integrator "
            f"returned {n_coordinates} coordinate column(s)."
        )
    if len(set(public_names)) != len(public_names):
        raise ValueError("coordinate_names must be unique.")
    if "source_modality" in public_names:
        raise ValueError("'source_modality' is reserved and cannot name a coordinate.")

    return {
        name: table.set_axis(public_names, axis=1)
        for name, table in coordinates.items()
    }


def validate_coordinate_columns(adata, coordinate_names, modality_name):
    """Avoid overwriting existing names with latent coordinates names."""
    collisions = set(adata.obs.columns).intersection(coordinate_names)
    if collisions:
        collision_names = ", ".join(sorted(collisions))
        raise ValueError(
            f"Coordinate name(s) {collision_names} already exist in modality "
            f"{modality_name!r} observation columns."
        )


def select_reference_cols(modalities, coordinate_names, reference_cols=None):
    """Observation covariates to carry into the bootstrap reference table.

    By default these are the columns shared by all modalities, in the first
    modality's order. An existing ``source_modality`` column is left out of the
    default, since the reference table records its own provenance there.
    """
    observations = [adata.obs for adata in modalities.values()]
    if reference_cols is None:
        return [
            column for column in observations[0].columns
            if column != "source_modality"
            and all(column in obs.columns for obs in observations)
        ]

    if isinstance(reference_cols, str):
        raise ValueError("reference_cols must be a sequence of names, not a string.")
    columns = list(reference_cols)
    if len(set(columns)) != len(columns):
        raise ValueError("reference_cols must not contain duplicates.")
    reserved = set(columns).intersection([*coordinate_names, "source_modality"])
    if reserved:
        raise ValueError(
            f"reference_cols cannot include the reserved name(s) {sorted(reserved)}."
        )
    for name, adata in modalities.items():
        missing = [column for column in columns if column not in adata.obs.columns]
        if missing:
            raise ValueError(
                f"reference_cols {missing} are missing from modality {name!r}."
            )
    return columns


def build_reference_obs(modalities, coordinates, columns):
    """Stack coordinates and covariates from all modalities' cells.

    Cell IDs are kept as they are, so they may repeat across modalities.
    Categorical columns with different levels across modalities are recoded to
    the union of levels (unordered), since concatenation would otherwise drop
    the categorical dtype.
    """
    tables = []
    for name, adata in modalities.items():
        table = coordinates[name].join(adata.obs[columns])
        table["source_modality"] = name
        tables.append(table)

    for column in columns:
        dtypes = [table[column].dtype for table in tables]
        if not all(isinstance(dtype, pd.CategoricalDtype) for dtype in dtypes):
            continue
        if all(dtype == dtypes[0] for dtype in dtypes):
            continue
        levels = dtypes[0].categories
        for dtype in dtypes[1:]:
            levels = levels.append(dtype.categories.difference(levels, sort=False))
        for table in tables:
            table[column] = table[column].astype(pd.CategoricalDtype(levels))
    return pd.concat(tables)


def join_coordinates(adata, coordinates):
    """Shallow copy of ``adata`` with coordinates added to its observations."""
    training = copy.copy(adata)
    training.obs = adata.obs.join(coordinates)
    return training


class SharedLatentSimulator(Simulator):
    """Multimodal simulator based on shared latent coordinates

    This wraps multiple single-modality simulators and ties them together by
    conditioning on the same cell-level latent representations (we call these
    "coordinates" in the code below, because they define a new coordinate system
    shared by all modalities). These latent coordinates must be formed through
    some integration method. For example, if the cells are the same across
    modalities (e.g., CITE-seq), we can use MOFA integration, and if they are
    not shared, then we can use scJoint or any other diagonal integration
    procedure.

    Parameters
    ----------
    simulators : mapping of str to Simulator
        Single modality simulators that we want to tie together into a
        multimodal simulator. We don't expect these to have been fitted (and
        will be refitting them anyways with new shared coordinate information).
    integrator : object, optional
        A method for defining conditioning information shared across modalities.
        It needs a ``fit_transform(modalities)`` method returning a dict with
        one coordinate DataFrame per modality, indexed by cell ID. Only required
        for :meth:`fit`.
    coordinate_names : sequence of str, optional
        Public coordinate names used by component formulas. Defaults to
        ``latent_1``, ``latent_2``, and so on.
    reference_cols : sequence of str, optional
        ``.obs`` columns, present in every modality, to resample jointly with
        the coordinates. Defaults to all columns shared across modalities.

    Attributes
    ----------
    coordinates_ : dict of str to pandas.DataFrame or None
        Training coordinates per modality, in each modality's cell order.
    coordinate_names_ : list of str or None
        Public coordinate names.
    reference_obs_ : pandas.DataFrame or None
        One row per training cell across modalities, with the coordinates,
        reference covariates and ``source_modality``.

    Examples
    --------
    .. code-block:: python

        import mudata as mu
        import numpy as np
        import pandas as pd
        from anndata import AnnData

        from scdesigner.integrators import ScJointIntegrator
        from scdesigner.simulators import (
            BernoulliCopula,
            NegBinCopula,
            SharedLatentSimulator,
        )

        rng = np.random.default_rng(0)
        genes = ["g0", "g1", "g2"]
        rna = AnnData(
            X=rng.poisson(3, size=(40, 3)).astype(np.float32),
            obs=pd.DataFrame(
                {"cell_type": pd.Categorical(["A", "B"] * 20)},
                index=[f"r{i}" for i in range(40)],
            ),
            var=pd.DataFrame(index=genes),
        )
        atac = AnnData(
            X=rng.binomial(1, 0.5, size=(40, 3)).astype(np.float32),
            obs=pd.DataFrame(
                {"cell_type": pd.Categorical(["B", "A"] * 20)},
                index=[f"a{i}" for i in range(40)],
            ),
            var=pd.DataFrame(index=genes),
        )
        mdata = mu.MuData({"rna": rna, "atac": atac})

        formula = "~ latent_1 + cell_type"
        joint = SharedLatentSimulator(
            {
                "rna": NegBinCopula(mean_formula=formula, device="cpu"),
                "atac": BernoulliCopula(mean_formula=formula, device="cpu"),
            },
            integrator=ScJointIntegrator(),
        )
        joint.fit(mdata)

        synthetic = joint.sample(n=20)
        obs = joint.reference_obs_.sample(n=10)
        predictions = joint.predict(obs=obs)
    """

    def __init__(
        self,
        simulators: Mapping[str, Simulator],
        *,
        integrator=None,
        coordinate_names=None,
        reference_cols=None,
    ):
        self.simulators = dict(simulators)
        self.integrator = integrator
        self.coordinate_names = coordinate_names
        self.reference_cols = reference_cols
        self.coordinate_names_ = None
        self.coordinates_ = None
        self.reference_obs_ = None

    @property
    def parameters(self):
        """Error because the parameters are in each modality's simulators."""
        raise AttributeError(
            """The parameters are saved in each modality's simulators.
            Inspect them with `self.simulators[name].parameters`."""
        )

    def fit(self, mdata, **kwargs):
        """Learn shared embeddings and train linked simulators

        We first use the integrator to learn shared embeddings across
        modalities. After this, we train each of the ``simulators`` components
        of the class using both the original formulas together with these shared
        embedding coordinates.

        Parameters
        ----------
        mdata : MuData
            Training data containing every modality in ``simulators``.
        **kwargs
            Forwarded to each component simulator's ``fit``.

        Raises
        ------
        ValueError
            The integrator is missing, or its coordinates, the coordinate
            names, or ``reference_cols`` are invalid. These checks all run
            before any component is fitted.
        """
        fit_transform = getattr(self.integrator, "fit_transform", None)
        if not callable(fit_transform):
            raise ValueError(
                "fit() requires an integrator with a fit_transform(modalities) method."
            )

        modalities = {name: mdata.mod[name] for name in self.simulators}
        validate_modalities(modalities)
        coordinates = rename_coordinates(
            align_coordinates(fit_transform(modalities), modalities),
            self.coordinate_names,
        )
        coordinate_names = list(next(iter(coordinates.values())).columns)
        for name, adata in modalities.items():
            validate_coordinate_columns(adata, coordinate_names, name)
        columns = select_reference_cols(
            modalities, coordinate_names, self.reference_cols
        )
        reference_obs = build_reference_obs(modalities, coordinates, columns)

        # discard earlier state, in case a component fails partway through
        self.coordinates_ = self.coordinate_names_ = self.reference_obs_ = None

        for name, simulator in self.simulators.items():
            training = join_coordinates(modalities[name], coordinates[name])
            simulator.fit(training, **kwargs)

        self.coordinates_ = coordinates
        self.coordinate_names_ = coordinate_names
        self.reference_obs_ = reference_obs

    def sample_conditioning(self, n, random_state=None):
        """Bootstrap conditioning information for n new cells

        Rows of ``reference_obs_`` are drawn uniformly with replacement, which
        keeps the joint relationship between coordinates, covariates and source
        modality. Modalities with more cells therefore contribute more rows.

        Parameters
        ----------
        n : int
            Number of synthetic cells.
        random_state : int or numpy.random.Generator, optional
            Seed for the bootstrap.

        Returns
        -------
        pandas.DataFrame
            ``n`` rows indexed ``synthetic:0``, ..., ``synthetic:{n - 1}``.

        Raises
        ------
        ValueError
            The simulator has not been fitted, or ``n`` is not a positive
            integer.
        """
        if self.reference_obs_ is None:
            raise ValueError("Call fit() before sampling new cells.")
        if n < 1:
            raise ValueError(f"n must be a positive integer, got {n!r}.")

        rng = np.random.default_rng(random_state)
        rows = rng.integers(len(self.reference_obs_), size=n)
        obs = self.reference_obs_.iloc[rows].copy()
        obs.index = pd.Index([f"synthetic:{i}" for i in range(n)])
        return obs

    def sample(
        self, obs=None, *, n=None, random_state=None, batch_size=1000, **kwargs
    ):
        """Sample a multimodal dataset at shared obs data

        We can work with either previously observed cells (``obs=...``) or
        hypothetical new cells (``n=...``). If giving ``obs``, every modality is
        simulated at exactly those rows. If setting ``n=...``, the rows are
        first drawn with :meth:`sample_conditioning`.

        Parameters
        ----------
        obs : pandas.DataFrame, optional
            Conditioning table, with all covariates the component formulas use.
        n : int, optional
            Number of cells to bootstrap from the training reference.
        random_state : int or numpy.random.Generator, optional
            Seed for the bootstrap only; measurement randomness follows each
            component simulator.
        batch_size : int, default 1000
            Forwarded to each component simulator.
        **kwargs
            Forwarded to each component simulator's ``sample``.

        Returns
        -------
        mudata.MuData
            One modality per simulator, paired by cell.

        Raises
        ------
        ValueError
            Both or neither of ``obs`` and ``n`` are supplied, ``n`` is invalid,
            or ``n`` is supplied before fitting.
        """
        if (obs is None) == (n is None):
            raise ValueError("Exactly one of obs or n must be supplied.")
        if n is not None:
            obs = self.sample_conditioning(n, random_state=random_state)

        # protect obs from in-place edits by component simulators
        modalities = {}
        for name, simulator in self.simulators.items():
            modalities[name] = simulator.sample(
                obs=obs.copy(), batch_size=batch_size, **kwargs
            )

        result = MuData(modalities)
        result.obs = obs.copy()
        return result

    def predict(self, obs, batch_size=1000, **kwargs):
        """Modality-specific parameter estimates at new covariates."""
        predictions = {}
        for name, simulator in self.simulators.items():
            predictions[name] = simulator.predict(
                obs=obs, batch_size=batch_size, **kwargs
            )
        return predictions

    def to(self, device):
        """Move each simulator to device."""
        for simulator in self.simulators.values():
            simulator.to(device)
        return self


def shared_latent(
    simulators: Mapping[str, Simulator],
    *,
    integrator=None,
    coordinate_names=None,
    reference_cols=None,
) -> SharedLatentSimulator:
    """Multimodal simulators from shared conditioning covariates.

    Parameters
    ----------
    simulators : mapping of str to Simulator
        Single modality simulators that we want to tie together into a
        multimodal simulator. We don't expect these to have been fitted (and
        will be refitting them anyways with new embedding information).
    integrator : object, optional
        A method for defining conditioning information shared across modalities.
        It needs a ``fit_transform(modalities)`` method returning a dict with
        one coordinate DataFrame per modality. Only required for ``fit``.
    coordinate_names : sequence of str, optional
        Public names for the integrator coordinates. Defaults to
        ``latent_1``, ``latent_2``, and so on.
    reference_cols : sequence of str, optional
        ``.obs`` columns, present in every modality, to resample jointly with
        the coordinates. Defaults to all columns shared across modalities.

    Returns
    -------
    SharedLatentSimulator
        A new simulator wrapping each modality's simulator and with shared
        conditioning information.

    Notes
    -----
    Each modality's formula should refer to ``latent_1``, ``latent_2``, for the
    shared latent coordinates which will be learned in the integration phase.
    You can modify ``coordinate_names`` to use your own names.

    These latent embedding coordinates tie together the modalities, which are
    conditionally independent given the shared embedding covariates. This
    general approach is based off the discussion in

    https://songdongyuan1994.github.io/scDesign3/docs/articles/scDesign3-multiomics-vignette.html

    Examples
    --------
    If you already have conditioning variables and just want to sample them in a
    more unified model object, you can use,

    .. code-block:: python

        joint = shared_latent({"rna": rna_model, "atac": atac_model})
        synthetic = joint.sample(obs=conditioning_table)

    If you want to learn the shared embedding coordinates and retrain the
    models, you can alternatively try the code below, where integrator is some
    module that embeds all modalities into shared coordinates. New cells are
    bootstrapped from the training coordinates and covariates.

    .. code-block:: python

        joint = shared_latent(
            {"rna": rna_model, "atac": atac_model}, integrator=integrator
        )
        joint.fit(training_mdata)
        synthetic = joint.sample(n=1000)
    """
    return SharedLatentSimulator(
        simulators,
        integrator=integrator,
        coordinate_names=coordinate_names,
        reference_cols=reference_cols,
    )
