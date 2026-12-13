"""Stage 1.7.1: stopping at the iteration limit must not certify an axis."""
from unittest.mock import patch
import numpy as np
from planning.anatomy import pedicle
from tests import phantoms


def test_search_window_reasons():
    s = np.arange(-4., 5.)
    assert pedicle._isthmus_index(s, s*s, (-1., 1.)) == (None, "insufficient_sections")
    assert pedicle._isthmus_index(s, s+10, (-3., 3.)) == (None, "minimum_at_window_edge")
    assert pedicle._isthmus_index(s, s*s, (-3., 3.))[0] is not None


def test_iteration_25_convergence_or_exhaustion():
    # Run the real locator; control only its stop signal for each side.
    mask, ct = phantoms.vertebra_phantom()
    angles = [1.] * 24 + [0.19] + [1., 2.] * 12 + [0.2]
    with patch.object(pedicle, "_angle_deg", side_effect=angles) as measured:
        result = pedicle.localize_pedicles(mask, ct, max_iter=25, tol_deg=0.2)
    assert measured.call_count == 50
    ok, failed = result.sides["+u"], result.sides["-u"]
    assert result.status == "partial"
    assert ok.status == "ok" and ok.iterations == 25 and ok.last_angle_change_deg == 0.19
    assert np.isfinite(ok.width_inscribed_outer) and ok.junction_profile is not None
    assert failed.status == "axis_not_converged" and failed.iterations == 25
    assert failed.last_angle_change_deg == 0.2 and failed.exit_reason == "iteration_limit"
    assert np.isnan(failed.width_inscribed_outer) and failed.junction_profile is None
