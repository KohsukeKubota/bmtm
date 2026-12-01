import numpy as np
import pytest

from bmtm.regions import Neighborhood


def test_neighborhood_endpoints_and_contains():
    nk = Neighborhood(threshold=50, half_width=10)
    assert (nk.lower, nk.upper) == (40, 60)
    y = np.array([39.999, 40.0, 50.0, 60.0, 60.001])
    np.testing.assert_array_equal(nk.contains(y), [False, True, True, True, False])


@pytest.mark.parametrize("h", [0.0, -1.0, np.inf, np.nan])
def test_neighborhood_rejects_bad_half_width(h):
    with pytest.raises(ValueError):
        Neighborhood(threshold=50, half_width=h)
