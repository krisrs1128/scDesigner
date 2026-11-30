"""Create multimodal simulators by conditioning on shared embeddings"""
import copy
from collections.abc import Mapping
from ..base.simulator import Simulator


def validate_share_latent_sample(obs, n):
    """Sampling validation checks

    We verify that the sampling call is formatted correctly and that the MuData
    package is present.
    """
    if (obs is None) == (n is None):
        raise ValueError("Exactly one of obs or n must be supplied.")
    try:
        from mudata import MuData
    except ImportError as exc:
        raise ImportError(
            """mudata must be installed for MuData output.
            Install scdesigner[multimodal]."""
        ) from exc
    return MuData


def align_coordinates(coordinates, modalities):
    """Align coordinate rows to each modality's cell order."""
    aligned = {}
    for name, adata in modalities.items():
        aligned[name] = coordinates[name].loc[adata.obs_names]
    return aligned


def rename_coordinates(coordinates, coordinate_names=None):
    """Rename coordinates from the integration

    By default we use the names ``latent_1``, ``latent_2``, ... so that we know
    how to write formulas in advance of the integration. The names can be
    customized with ``coordinate_names``.
    """
    source_names = list(next(iter(coordinates.values())).columns)
    if coordinate_names is None:
        public_names = [f"latent_{i}" for i in range(1, len(source_names) + 1)]

    else:
        public_names = list(coordinate_names)

    # map from original to updated names
    name_map = dict(zip(source_names, public_names))
    return {
        name: table.rename(columns=name_map)
        for name, table in coordinates.items()
    }


def validate_coordinate_columns(adata, coordinates, modality_name):
    """Avoid overwriting existing names with latent coordinates names."""
    collisions = set(adata.obs.columns).intersection(coordinates.columns)
    if collisions:
        collision_names = ", ".join(sorted(collisions))
        raise ValueError(
            f"""Coordinate name(s) {collision_names} already exist in modality
            {modality_name!r} observation columns."""
        )


def join_coordinates(adata, coordinates, modality_name):
    """Join coordinates to observations, rejecting duplicate column names."""

    validate_coordinate_columns(adata, coordinates, modality_name)
    training = copy.copy(adata)
    training.obs = training.obs.join(coordinates)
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
        It should have a ``fit_transform(modalities)`` method for learning the
        shared latent coordinates. Optionally, it can include a ``sample(n,
        random_state=None)`` method that returns new shared embeddings using the
        public coordinate names.
    coordinate_names : sequence of str, optional
        Public coordinate names used by component formulas. Defaults to
        ``latent_1``, ``latent_2``, and so on.
    """

    def __init__(
        self,
        simulators: Mapping[str, Simulator],
        *,
        integrator=None,
        coordinate_names=None,
    ):
        self.simulators = dict(simulators)
        self.integrator = integrator
        self.coordinate_names = coordinate_names
        self.coordinate_names_ = None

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
        """
        # learn the shared coordinates
        modalities = {name: mdata.mod[name] for name in self.simulators}
        coordinates = self.integrator.fit_transform(modalities)
        aligned = align_coordinates(coordinates, modalities)
        self.coordinates_ = rename_coordinates(aligned, self.coordinate_names)
        self.coordinate_names_ = list(
            next(iter(self.coordinates_.values())).columns
        )

        # train each simulator with embedding coordinates
        for name, simulator in self.simulators.items():
            training = join_coordinates(
                modalities[name], self.coordinates_[name], name
            )
            simulator.fit(training, **kwargs)

    def sample_conditioning(self, n, random_state=None):
        """Sample hypothetical embeddings for n new cells"""
        sampler = getattr(self.integrator, "sample", None)
        if not callable(sampler):
            raise NotImplementedError(
                """If requesting sample(n=...), the integrator must have a
                sample() function."""
            )
        return sampler(n, random_state=random_state)

    def sample(
        self, obs=None, *, n=None, random_state=None, batch_size=1000, **kwargs
    ):
        """Sample a multimodal dataset at shared obs data

        We can work with either previously observed cells (``obs=...``) or
        hypothetical new cells (``n=...``). If giving ``obs``, we will condition
        on shared embeddings for data used during training. If setting ``n
        =...```, then the integrator object must have a way of sampling shared
        latent embeddings.

        Raises
        ------
        ValueError
            Both or neither of ``obs`` and ``n`` are supplied.
        NotImplementedError
            ``n`` is supplied but the integrator has no sampling capability.
        ImportError
            MuData output is requested without the optional mudata dependency.
        """
        # validation checks
        MuData = validate_share_latent_sample(obs, n)
        if n is not None:
            obs = self.sample_conditioning(n, random_state=random_state)

        # sample each modality
        modalities = {}
        for name, simulator in self.simulators.items():
            modalities[name] = simulator.sample(
                obs=obs, batch_size=batch_size, **kwargs
            )

        # organize and return data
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
        """Move each simulators to device."""
        for simulator in self.simulators.values():
            simulator.to(device)
        return self


def shared_latent(
    simulators: Mapping[str, Simulator],
    *,
    integrator=None,
    coordinate_names=None,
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
        It should have a ``fit_transform(modalities)`` method for learning the
        shared embeddings. Optionally, it can include a ``sample(n,
        random_state=None)`` method that returns new shared embeddings using the
        public coordinate names.
    coordinate_names : sequence of str, optional
        Public names for the integrator coordinates. Defaults to
        ``latent_1``, ``latent_2``, and so on.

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
    module that allows us to sample new cell's embedding.

    .. code-block:: python

        joint = shared_latent(
            {"rna": rna_model, "atac": atac_model}, integrator=integrator
        )
        joint.fit(training_mdata)
        synthetic = joint.sample(n=1000)
    """
    return SharedLatentSimulator(
        simulators, integrator=integrator, coordinate_names=coordinate_names
    )
