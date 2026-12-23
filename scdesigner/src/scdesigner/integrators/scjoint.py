"""Integrate unpaired RNA and ATAC cells with scJoint."""

import math
import os
from collections.abc import Mapping

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse
from sklearn.decomposition import PCA

from ._scjoint_backend import (
    KNN_NEIGHBORS,
    N_DIMS,
    resolve_source_dir,
    run_scjoint,
)


def validate_modality(adata, name):
    """Check that one modality is non-empty and has unique gene names."""
    if adata.n_obs == 0:
        raise ValueError(f"Modality {name!r} has no cells.")
    if not adata.var_names.is_unique:
        duplicates = adata.var_names[adata.var_names.duplicated()].unique()
        raise ValueError(
            f"Modality {name!r} has duplicate var_names, for example "
            f"{', '.join(map(str, duplicates[:5]))}."
        )


def binarize(adata, genes, name):
    """Return the ``X > 0`` indicator matrix over ``genes``."""
    if adata.X is None:
        raise ValueError(f"Modality {name!r} has no .X matrix.")
    values = adata[:, genes].X
    if sparse.issparse(values):
        values = sparse.csr_matrix(values)
        stored = values.data
    else:
        values = stored = np.asarray(values)
    if not np.isfinite(stored).all():
        raise ValueError(f"Modality {name!r} has NaN or infinite values in .X.")
    return sparse.csr_matrix(values > 0).astype(np.int8)


class ScJointIntegrator:
    """Train scJoint on CPU and return shared coordinates for RNA and ATAC cells.

    scJoint uses labeled RNA cells and unlabeled ATAC gene-activity cells over
    their shared ``var_names``, binarized as ``X > 0`` for training only. The
    native 64-dimensional embeddings are optionally reduced with a pooled PCA.

    Parameters
    ----------
    rna_key, atac_key : str, default="rna", "atac"
        Keys of the two modalities passed to :meth:`fit_transform`.
    label_key : str, default="cell_type"
        Column of RNA ``obs`` holding cell types. Not required for ATAC.
    n_components : int or None, default=2
        Number of pooled principal components (at most 64). ``None`` keeps the
        raw 64-dimensional embeddings.
    batch_size : int, default=32
        Cells per training batch (at least 2).
    epochs_stage1, epochs_stage3 : int, default=10
        Training epochs for the two scJoint stages.
    random_state : int, default=1
        Torch seed.
    source_dir : str or os.PathLike, optional
        Local scJoint checkout. Otherwise the pinned commit is downloaded on
        first fit and cached.

    Attributes
    ----------
    genes_ : list of str
        Sorted shared genes used for training.
    embeddings_ : dict of str to numpy.ndarray
        Native 64-dimensional embeddings in each modality's cell order.
    pca_ : sklearn.decomposition.PCA or None
        Fitted pooled PCA, or ``None`` when ``n_components`` is None.
    coordinates_ : dict of str to pandas.DataFrame
        Coordinates returned by :meth:`fit_transform`.
    """

    def __init__(
        self,
        *,
        rna_key: str = "rna",
        atac_key: str = "atac",
        label_key: str = "cell_type",
        n_components: int | None = 2,
        batch_size: int = 32,
        epochs_stage1: int = 10,
        epochs_stage3: int = 10,
        random_state: int = 1,
        source_dir: str | os.PathLike | None = None,
    ):
        if rna_key == atac_key:
            raise ValueError(f"rna_key and atac_key must differ, both are {rna_key!r}.")
        if n_components is not None and not (1 <= n_components <= N_DIMS):
            raise ValueError(f"n_components must be between 1 and {N_DIMS}, got {n_components!r}.")
        if batch_size < 2:
            raise ValueError(f"batch_size must be >= 2, got {batch_size!r}.")
        if epochs_stage1 < 0 or epochs_stage3 < 0:
            raise ValueError("epochs_stage1 and epochs_stage3 must be >= 0.")
        if random_state < 0:
            raise ValueError(f"random_state must be >= 0, got {random_state!r}.")

        self.rna_key = rna_key
        self.atac_key = atac_key
        self.label_key = label_key
        self.n_components = n_components
        self.batch_size = batch_size
        self.epochs_stage1 = epochs_stage1
        self.epochs_stage3 = epochs_stage3
        self.random_state = random_state
        self.source_dir = source_dir

    def validate_cell_counts(self, n_rna, n_atac):
        """Reject dataset sizes that trigger upstream scJoint bugs."""
        if n_rna < KNN_NEIGHBORS:
            raise ValueError(
                f"scJoint's KNN step uses {KNN_NEIGHBORS} neighbors and needs at "
                f"least that many RNA cells, got {n_rna}."
            )
        if n_atac < 2:
            raise ValueError(f"scJoint needs at least 2 ATAC cells, got {n_atac}.")
        if self.epochs_stage1 == 0 and self.epochs_stage3 == 0:
            return

        # Upstream runs n_atac // batch_size steps per epoch.
        steps = n_atac // self.batch_size
        if steps == 0:
            raise ValueError(
                f"batch_size={self.batch_size} exceeds the {n_atac} ATAC cells, so "
                "scJoint would silently skip training. Use a smaller batch_size."
            )
        # A trailing 1-cell RNA batch divides by zero in upstream's loss.
        if n_rna % self.batch_size == 1 and steps >= math.ceil(n_rna / self.batch_size):
            raise ValueError(
                f"batch_size={self.batch_size} leaves a training batch with a single "
                f"RNA cell out of {n_rna}, which crashes scJoint's loss. Use a "
                "different batch_size."
            )

    def fit_transform(
        self,
        modalities: Mapping[str, AnnData],
    ) -> dict[str, pd.DataFrame]:
        """Train scJoint on CPU and return cell-indexed shared coordinates."""
        keys = (self.rna_key, self.atac_key)
        if set(modalities) != set(keys):
            raise ValueError(
                f"modalities must have exactly the keys {list(keys)}, got {list(modalities)}."
            )

        rna, atac = modalities[self.rna_key], modalities[self.atac_key]
        validate_modality(rna, self.rna_key)
        validate_modality(atac, self.atac_key)
        genes = sorted(set(rna.var_names) & set(atac.var_names))
        if not genes:
            raise ValueError("The two modalities have no var_names in common.")
        if self.label_key not in rna.obs.columns:
            raise ValueError(f"Modality {self.rna_key!r} has no obs column {self.label_key!r}.")
        labels = rna.obs[self.label_key]
        if labels.isna().any():
            raise ValueError(f"obs column {self.label_key!r} has missing values.")

        self.validate_cell_counts(rna.n_obs, atac.n_obs)
        n_cells = rna.n_obs + atac.n_obs
        if self.n_components is not None and self.n_components > min(n_cells, N_DIMS):
            raise ValueError(
                f"n_components={self.n_components} exceeds min(n_cells, {N_DIMS}) "
                f"= {min(n_cells, N_DIMS)}."
            )

        rna_matrix = binarize(rna, genes, self.rna_key)
        atac_matrix = binarize(atac, genes, self.atac_key)
        codes, types = pd.factorize(labels, sort=True)

        rna_embeddings, atac_embeddings = run_scjoint(
            resolve_source_dir(self.source_dir),
            rna_matrix,
            atac_matrix,
            codes,
            n_genes=len(genes),
            n_types=len(types),
            batch_size=self.batch_size,
            epochs_stage1=self.epochs_stage1,
            epochs_stage3=self.epochs_stage3,
            seed=self.random_state,
        )
        self.genes_ = genes
        self.embeddings_ = {self.rna_key: rna_embeddings, self.atac_key: atac_embeddings}

        pooled = np.concatenate([rna_embeddings, atac_embeddings], axis=0)
        if self.n_components is None:
            self.pca_ = None
            projected = pooled
        else:
            self.pca_ = PCA(n_components=self.n_components, svd_solver="full")
            projected = self.pca_.fit_transform(pooled)

        columns = [f"latent_{i}" for i in range(1, projected.shape[1] + 1)]
        split = {
            self.rna_key: projected[:rna.n_obs],
            self.atac_key: projected[rna.n_obs:],
        }
        self.coordinates_ = {
            key: pd.DataFrame(split[key], index=modalities[key].obs_names, columns=columns)
            for key in keys
        }
        return self.coordinates_
