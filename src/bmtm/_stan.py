"""Thin wrapper around CmdStanPy: cached compilation and sampling.

Compiled executables are cached under ``~/.cache/bmtm/<sha12>/`` where
``<sha12>`` is the first 12 hex digits of the SHA-256 of the Stan source.
Compilation happens in a private temporary directory that is atomically
renamed into place, so concurrent processes never see a half-built cache
entry. Sampling writes CmdStan CSV files to a temporary directory that is
removed as soon as the draws have been read.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import shutil
import tempfile
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["MODEL_NAMES", "StanDraws", "compile_model", "sample", "cache_dir"]

MODEL_NAMES = ("outside_sm", "outside_sm_hier", "inside_mix", "inside_mix_hier")


def cache_dir() -> Path:
    """Return the root directory of the compiled-model cache.

    Returns
    -------
    pathlib.Path
        ``$BMTM_CACHE_DIR`` if set, otherwise ``~/.cache/bmtm``.
    """
    env = os.environ.get("BMTM_CACHE_DIR")
    return Path(env).expanduser() if env else Path.home() / ".cache" / "bmtm"


@contextlib.contextmanager
def _quiet_cmdstanpy() -> Iterator[None]:
    from cmdstanpy.utils import get_logger

    logger = get_logger()  # make CmdStanPy configure its logger first
    old_level, old_disabled = logger.level, logger.disabled
    logger.setLevel(logging.ERROR)
    try:
        yield
    finally:
        logger.setLevel(old_level)
        logger.disabled = old_disabled


def _stan_source(name: str) -> str:
    if name not in MODEL_NAMES:
        raise ValueError(f"unknown model {name!r}; expected one of {MODEL_NAMES}")
    return (
        resources.files("bmtm")
        .joinpath("stan", f"{name}.stan")
        .read_text(encoding="utf-8")
    )


def compile_model(name: str):
    """Compile (or load from the cache) one of the packaged Stan models.

    Parameters
    ----------
    name : str
        One of ``MODEL_NAMES``.

    Returns
    -------
    cmdstanpy.CmdStanModel
        Model backed by the cached executable.

    Notes
    -----
    The cache key is the SHA-256 of the Stan source, so editing a model
    triggers a recompilation and stale executables are never reused. Safe to
    call from several processes at once: each compiles into its own temporary
    directory and the first to finish renames it into place; the others
    discard their build and use the winner's.
    """
    from cmdstanpy import CmdStanModel, compile_stan_file

    source = _stan_source(name)
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()[:12]
    root = cache_dir()
    final = root / digest
    stan_file = final / f"{name}.stan"
    exe_file = final / name
    with _quiet_cmdstanpy():
        if not exe_file.exists():
            root.mkdir(parents=True, exist_ok=True)
            tmp = Path(tempfile.mkdtemp(prefix=f".{digest}-", dir=root))
            try:
                tmp_stan = tmp / f"{name}.stan"
                tmp_stan.write_text(source, encoding="utf-8")
                compile_stan_file(tmp_stan)
                # Remove intermediates; keep only the source and executable.
                for p in tmp.iterdir():
                    if p.name not in (f"{name}.stan", name):
                        p.unlink()
                tmp.chmod(0o755)
                try:
                    os.rename(tmp, final)
                except OSError:
                    # Another process won the race (or a broken entry exists).
                    if not exe_file.exists():
                        raise
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
        return CmdStanModel(stan_file=stan_file, exe_file=exe_file)


@dataclass
class StanDraws:
    """Posterior draws and convergence diagnostics of one Stan fit.

    Attributes
    ----------
    draws : dict of str to numpy.ndarray
        Stan variable name to draws of shape ``(chains * draws_per_chain, ...)``
        (chains are stacked, chain 1 first). Zero-size variables are
        absent, since CmdStan writes no columns for them.
    chains : int
        Number of chains.
    draws_per_chain : int
        Post-warmup draws per chain.
    num_divergent : int
        Total number of divergent post-warmup transitions.
    max_rhat : float
        Largest rank-normalized split R-hat over all non-constant model
        quantities; ``inf`` if it is undefined for one of them (e.g. a chain
        stuck at a single value).
    min_ess_bulk : float
        Smallest bulk effective sample size over the same quantities (``0`` if
        undefined).
    """

    draws: dict[str, np.ndarray]
    chains: int
    draws_per_chain: int
    num_divergent: int
    max_rhat: float
    min_ess_bulk: float

    def __getitem__(self, name: str) -> np.ndarray:
        return self.draws[name]

    def __contains__(self, name: object) -> bool:
        return name in self.draws

    def keys(self):
        """Return the names of the Stan variables."""
        return self.draws.keys()


def _diagnostics(fit) -> tuple[float, float]:
    summary = fit.summary()
    summary = summary.loc[[not str(i).endswith("__") for i in summary.index]]
    # Quantities that are constant across all draws (e.g. a fixed location)
    # have undefined R-hat / ESS and are ignored. A NaN for a varying quantity
    # (e.g. one chain stuck at a single value) is reported as a failure.
    varying = summary["StdDev"].to_numpy(dtype=float) > 0
    rhat = summary["R_hat"].to_numpy(dtype=float)[varying]
    ess = summary["ESS_bulk"].to_numpy(dtype=float)[varying]
    if rhat.size == 0:
        return float("nan"), float("nan")
    max_rhat = float(np.max(np.where(np.isnan(rhat), np.inf, rhat)))
    min_ess = float(np.min(np.where(np.isnan(ess), 0.0, ess)))
    return max_rhat, min_ess


def sample(
    model,
    data: Mapping[str, Any],
    *,
    chains: int = 4,
    warmup: int = 3000,
    draws: int = 3000,
    adapt_delta: float = 0.8,
    seed: int | None = None,
    parallel_chains: int | None = None,
    inits: Any = None,
    sig_figs: int = 12,
) -> StanDraws:
    """Run NUTS and return the draws as numpy arrays.

    Parameters
    ----------
    model : cmdstanpy.CmdStanModel or str
        A compiled model, or the name of a packaged model (compiled on demand).
    data : mapping
        Stan data (numpy arrays are accepted).
    chains, warmup, draws : int
        Number of chains, warmup iterations and post-warmup draws per chain.
    adapt_delta : float
        Target acceptance statistic of NUTS adaptation.
    seed : int, optional
        Random seed passed to CmdStan.
    parallel_chains : int, optional
        Number of chains run in parallel (CmdStanPy default if ``None``).
    inits : optional
        Initial values, as accepted by ``CmdStanModel.sample``.
    sig_figs : int
        Significant digits of the CmdStan CSV output. The CmdStan default (6)
        causes rounding errors of order 1e-3 in derived quantities.

    Returns
    -------
    StanDraws
    """
    if isinstance(model, str):
        model = compile_model(model)
    with _quiet_cmdstanpy(), tempfile.TemporaryDirectory(prefix="bmtm-") as out:
        fit = model.sample(
            data=dict(data),
            chains=chains,
            iter_warmup=warmup,
            iter_sampling=draws,
            adapt_delta=adapt_delta,
            seed=seed,
            parallel_chains=parallel_chains,
            inits=inits,
            output_dir=out,
            sig_figs=sig_figs,
            show_progress=False,
            show_console=False,
        )
        variables = {k: np.asarray(v) for k, v in fit.stan_variables().items()}
        num_divergent = int(np.sum(fit.divergences))
        max_rhat, min_ess = _diagnostics(fit)
    return StanDraws(
        draws=variables,
        chains=chains,
        draws_per_chain=draws,
        num_divergent=num_divergent,
        max_rhat=max_rhat,
        min_ess_bulk=min_ess,
    )
