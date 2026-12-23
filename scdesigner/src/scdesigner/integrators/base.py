"""The interface shared by integration methods."""

from collections.abc import Mapping
from typing import Protocol, runtime_checkable

import pandas as pd
from anndata import AnnData


@runtime_checkable
class Integrator(Protocol):
    """Learn a coordinate system shared by several modalities.

    Any object with a matching ``fit_transform`` method satisfies this protocol;
    there is no need to inherit from it.
    """

    def fit_transform(
        self,
        modalities: Mapping[str, AnnData],
    ) -> dict[str, pd.DataFrame]:
        """Fit the integration and return each modality's coordinates.

        Parameters
        ----------
        modalities : mapping of str to anndata.AnnData
            One dataset per modality. Modalities may have different numbers of
            cells and features. Inputs are not modified.

        Returns
        -------
        dict of str to pandas.DataFrame
            One table per modality, under the same keys as ``modalities``. Each
            table's index matches that modality's ``obs_names``, in order, and
            all tables have the same columns, which are coordinates in a shared
            system.
        """
        ...
