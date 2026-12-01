"""The :class:`Posterior` result object returned by BMTM and HBMTM fits."""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .metrics import hdi
from .regions import Neighborhood

__all__ = ["Posterior"]


def _label_array(labels: Sequence[Hashable]) -> np.ndarray:
    """Return labels as a 1-D array, with a native dtype when it is lossless."""
    as_obj = np.empty(len(labels), dtype=object)
    as_obj[:] = list(labels)
    try:
        native = np.asarray(list(labels))
    except (ValueError, TypeError):
        return as_obj
    if native.shape == (len(labels),) and native.dtype != object:
        pairs = zip(native.tolist(), labels, strict=True)
        if all(n == x and type(n) is type(x) for n, x in pairs):
            return native
    return as_obj


@dataclass
class Posterior:
    """Posterior of a BMTM / HBMTM fit.

    Attributes
    ----------
    groups : numpy.ndarray
        Original group labels in sorted order, shape ``(G,)``. Column ``g``
        of every ``(S, G)`` array refers to ``groups[g]``.
    neighborhood : Neighborhood
        The threshold neighborhood ``N_K``.
    effect_draws : numpy.ndarray
        Draws of ``Delta`` with shape ``(S, G)`` (``S = chains * draws``).
        ``NaN`` columns mark groups that could not be estimated (BMTM only:
        no observation inside ``N_K``).
    theta_hat : pandas.DataFrame
        First-step point estimates (posterior means) indexed by group, with
        columns ``a``, ``b``, ``q``.
    params : dict of str to numpy.ndarray
        Second-step draws ``beta``, ``omega``, ``delta`` and ``pi`` (each
        ``(S, G)``). ``pi`` is the weight of the bunching density, which is
        not normalized on ``N_K``; it is not the population mixing weight.
    diagnostics : pandas.DataFrame
        One row per Stan fit with columns ``step`` (``"outside"`` or
        ``"inside"``), ``group`` (``None`` for the joint HBMTM fits),
        ``seed``, ``num_divergent``, ``max_rhat``, ``min_ess_bulk`` and
        ``seconds`` (wall time of the fit, including CmdStan start-up).
    n_inside : numpy.ndarray
        Number of observations of each group in ``N_K``, shape ``(G,)``.
    n_outside : numpy.ndarray
        Number of observations of each group outside ``N_K``, shape ``(G,)``.
    model : str
        ``"BMTM"`` or ``"HBMTM"``.
    bunching_mean : str
        Definition of the bunching term of ``Delta`` used for ``effect_draws``.
    effect_theta : str
        ``"draws"`` or ``"posterior_mean"``: the first-step ``theta`` used in
        the non-bunching term of ``Delta``. The first-step draws themselves
        are not stored; :attr:`theta_hat` is.
    """

    groups: np.ndarray
    neighborhood: Neighborhood
    effect_draws: np.ndarray
    theta_hat: pd.DataFrame
    params: dict[str, np.ndarray]
    diagnostics: pd.DataFrame
    n_inside: np.ndarray
    n_outside: np.ndarray
    model: str = ""
    bunching_mean: str = "untruncated"
    effect_theta: str = "draws"

    @property
    def n_draws(self) -> int:
        """Number of posterior draws ``S``."""
        return int(self.effect_draws.shape[0])

    def summary(self, prob: float = 0.9) -> pd.DataFrame:
        """Posterior median and HDI of ``Delta`` per group.

        Parameters
        ----------
        prob : float, default 0.9
            Probability content of the highest density interval.

        Returns
        -------
        pandas.DataFrame
            One row per group, in the order of :attr:`groups`, with columns
            ``group``, ``effect_median``, ``hdi_lower``, ``hdi_upper``,
            ``n_inside`` and ``n_outside``.
        """
        draws = self.effect_draws
        lower, upper = hdi(draws, prob=prob, axis=0)
        return pd.DataFrame(
            {
                "group": self.groups,
                "effect_median": np.median(draws, axis=0),
                "hdi_lower": lower,
                "hdi_upper": upper,
                "n_inside": np.asarray(self.n_inside, dtype=np.int64),
                "n_outside": np.asarray(self.n_outside, dtype=np.int64),
            }
        )

    def group_index(self, label: Hashable) -> int:
        """Return the column index of a group label.

        Parameters
        ----------
        label : hashable
            A label in :attr:`groups`.

        Returns
        -------
        int
        """
        for i, g in enumerate(self.groups.tolist()):
            if g == label:
                return i
        raise KeyError(label)
