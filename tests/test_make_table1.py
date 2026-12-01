"""Fast tests of make_table1.py, including --complete-rdd-only."""

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("yaml")

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
sys.path.insert(0, str(EXPERIMENTS))

import _common  # noqa: E402
import make_table1  # noqa: E402


def _table_replication(results: Path, replication: int, rdd_nan: bool) -> None:
    g = 4
    truth = np.arange(g, dtype=float)
    rdd = truth + 1.0
    if rdd_nan:
        rdd[2] = np.nan
    arrays = {"true_effect": truth, "rdd": rdd}
    for m in ("bmtm", "hbmtm"):
        arrays[f"{m}_median"] = truth + 0.5
        arrays[f"{m}_lower"] = truth - 1.0
        arrays[f"{m}_upper"] = truth + 1.0
    path = _common.replication_path(results, "A", replication)
    _common.save_replication(
        path, arrays, {"replication": replication, "hdi_prob": 0.9}
    )


@pytest.mark.parametrize("complete", [False, True])
def test_make_table1_complete_rdd_only(tmp_path, capsys, complete):
    results = tmp_path / "results"
    for r, nan in enumerate([False, True, False, True, True]):
        _table_replication(results, r, nan)
    argv = ["--results", str(results), "--scenarios", "A"]
    if complete:
        argv.append("--complete-rdd-only")
    assert make_table1.main(argv) == 0
    out = capsys.readouterr().out
    agg = make_table1.pd.read_csv(results / "table1.csv")
    n_rep = agg.loc[(agg.method == "HBMTM") & (agg.metric == "MAE"), "n_rep"]
    assert int(n_rep.iloc[0]) == (2 if complete else 5)
    n_rep_rdd = agg.loc[(agg.method == "RDD") & (agg.metric == "MAE"), "n_rep"]
    assert int(n_rep_rdd.iloc[0]) == (2 if complete else 5)
    if complete:
        assert "Replications excluded (RDD NaN in some group): (A) 3" in out
        assert "(A) 3" in (results / "table1.md").read_text()
        assert set(agg["n_excluded"]) == {3}
    else:
        assert "excluded (RDD NaN" not in out
        assert "n_excluded" not in agg.columns


def test_make_table1_collect_counts_excluded(tmp_path):
    results = tmp_path / "results"
    for r, nan in enumerate([True, False, True]):
        _table_replication(results, r, nan)
    excluded: dict[str, int] = {}
    long = make_table1.collect(
        results, ["A"], "omit", complete_rdd_only=True, excluded=excluded
    )
    assert excluded == {"A": 2}
    assert sorted(long["replication"].unique()) == [1]
