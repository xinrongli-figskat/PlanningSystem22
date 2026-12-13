"""Phase 1.7: public feature entry, calibration, fingerprints and disk labels."""
import copy
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import SimpleITK as sitk

from planning import features as F
from planning.calibration import LinearCalibration, fit_internal_calibration
from planning.feature_pipeline import prepare_anatomy, extract_features, export_region_labels
from planning.params import load_params, parameter_fingerprint
from planning.plan import Plan
from planning.coords import Volume
from planning.anatomy.pedicle import PedicleResult
from tests import phantoms
from tests.test_anatomy import _pedicles

_CACHE = {}


def _context():
    if not _CACHE:
        mask, ct = phantoms.vertebra_phantom()
        vol = Volume.from_sitk(ct)
        with patch("planning.feature_pipeline.localize_pedicles", return_value=_pedicles()):
            anatomy = prepare_anatomy(vol, mask)
        side = next(s for s in anatomy.pedicles.sides.values() if s.status == "ok")
        sign = 1 if side.isthmus_center[0] > 0 else -1
        axis = phantoms.pedicle_direction(sign)
        plan = Plan(phantoms.ISTHMUS[sign] - 20 * axis, axis, 45, 5.5, 3.5,
                    "test", "L" if side.side_lps == "left" else "R")
        _CACHE.update(vol=vol, anatomy=anatomy, plan=plan)
    return _CACHE["vol"], _CACHE["anatomy"], _CACHE["plan"]


def _raises(function, word):
    try:
        function()
    except (ValueError, FileExistsError) as error:
        assert word in str(error), str(error)
    else:
        raise AssertionError("invalid input accepted: " + word)


def test_calibration_reference_mapping_and_missing_values():
    cal = fit_internal_calibration(60, -100, source="synthetic_roi")
    assert abs(cal.apply(60) - 77) < 1e-10
    assert abs(cal.apply(-100) + 69) < 1e-10
    assert abs(cal.slope - 0.9125) < 1e-10
    assert abs(cal.intercept - 22.25) < 1e-10
    assert np.isnan(cal.apply(np.nan))
    for a, b in ((60, 60), (-100, 60), (np.nan, 0), (np.inf, -100)):
        _raises(lambda: fit_internal_calibration(a, b, source="test"), "calibration")
    _raises(lambda: LinearCalibration(-1, 0, "test"), "calibration")
    _raises(lambda: LinearCalibration(1, 0, ""), "source")


def test_parameter_fingerprint_content_and_live_file():
    p = load_params()
    same = dict(reversed(list(p.items())))
    assert parameter_fingerprint(p) == parameter_fingerprint(same)
    changed = copy.deepcopy(p)
    changed["zones"]["entry_length_mm"] += 0.1
    assert parameter_fingerprint(p) != parameter_fingerprint(changed)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "params.json"
        path.write_text(json.dumps(p), encoding="utf-8")
        assert parameter_fingerprint(load_params(path)) == parameter_fingerprint(p)
        path.write_text(json.dumps(changed), encoding="utf-8")
        assert parameter_fingerprint(load_params(path)) == parameter_fingerprint(changed)
    p["sampling"]["dt_mm"] = 0
    _raises(lambda: parameter_fingerprint(p), "sampling.dt_mm")


def test_unified_features_match_components_and_repeat():
    vol, anatomy, plan = _context()
    out = extract_features(vol, anatomy, plan)
    flags = []
    z = F.zone_features(vol, anatomy.phi_bone, plan, out["t_in_mm"],
                        out["t_pb_mm"], flags=flags)
    f5 = F.thread_shell_feature(vol, anatomy.phi_bone, plan, out["t_in_mm"])
    f6 = F.segment_variation_feature(vol, anatomy.phi_bone, plan, out["t_in_mm"])
    for key, value in dict(z, **f5, **f6).items():
        assert np.isclose(out[key], value, equal_nan=True), (key, out[key], value)
    assert abs(out["f4_body_hu"] - 250) <= 3
    assert np.isfinite(out["f8_fill_ratio"]) and out["f9_offset_deg"] < 0.5
    assert out["params_fingerprint"] == parameter_fingerprint(load_params())
    assert not any(key.endswith("_bmd") for key in out)
    assert json.dumps(out, sort_keys=True) == json.dumps(extract_features(vol, anatomy, plan), sort_keys=True)
    cal = fit_internal_calibration(60, -100, source="synthetic_roi")
    converted = extract_features(vol, anatomy, plan, calib=cal)
    assert abs(converted["f5_thread_bmd"] - cal.apply(out["f5_thread_hu"])) < 1e-9
    assert abs(converted["f6_sd_bmd"] - cal.slope * out["f6_sd_hu"]) < 1e-9
    assert converted["f6_cv"] == out["f6_cv"]  # HU CV is never relabelled as BMD.
    assert converted["calibration_fingerprint"] != ""
    assert "calibration_reference_unvalidated" in converted["qc_flags"]


def test_unified_rejects_stale_context_and_flags_bad_plan():
    vol, anatomy, plan = _context()
    changed = load_params()
    changed["f4"]["cortical_margin_mm"] += 1
    _raises(lambda: extract_features(vol, anatomy, plan, params=changed), "prepare_anatomy")
    other = Volume.from_sitk(vol.to_sitk())
    _raises(lambda: extract_features(other, anatomy, plan), "prepare_anatomy")
    bad = Plan(plan.entry, plan.axis, 0, 5.5, side=plan.side)
    out = extract_features(vol, anatomy, bad)
    assert "invalid_plan" in out["qc_flags"] and np.isnan(out["f5_thread_hu"])
    outside = Plan([1000, 1000, 1000], plan.axis, 20, 5.5, 3.5, side=plan.side)
    out = extract_features(vol, anatomy, outside)
    assert np.isnan(out["f1_entry_hu"]) and out["geometry_status"] == "indeterminate"
    no_side = Plan(plan.entry, plan.axis, 20, 5.5)
    out = extract_features(vol, anatomy, no_side)
    assert "pedicle_side_unavailable" in out["qc_flags"] and np.isnan(out["f8_fill_ratio"])


def test_axis_intervals_exclude_air_and_include_tip():
    class Slabs:
        def query(self, points):
            x = points[:, 0]
            return np.minimum(np.maximum(2-x, x-5), np.maximum(7-x, x-11))
    plan = Plan([0, 0, 0], [1, 0, 0], 12.1, 2)
    out = F.axis_bone_features(plan, Slabs(), step=0.25)
    assert abs(out["f7_insert_len_mm"] - 7) < 1e-8, out
    assert abs(out["f7_first_contiguous_mm"] - 3) < 1e-8
    assert out["axis_reentry"] and out["axis_exit"]
    short = Plan([0, 0, 0], [1, 0, 0], 2.1, 2)
    assert abs(F.axis_bone_features(short, Slabs(), step=0.25)["f7_insert_len_mm"] - 0.1) < 1e-8


def test_shell_volume_weights_and_invalid_hu_coverage():
    from planning.screw_sampling import ScrewGrid
    vol, anatomy, plan = _context()
    grid = ScrewGrid(np.zeros((3, 3)), np.ones(3), np.ones(3),
                     np.array([1., 3., 6.]), 1., 1.)
    params = load_params()
    params["qc"]["min_points"] = 1
    with patch("planning.features.sample_screw_grid", return_value=grid), \
         patch("planning.features.interp_trilinear", return_value=np.array([100., 300., np.nan])), \
         patch.object(anatomy.phi_bone, "query", return_value=np.array([-1., -1., -1.])):
        out = F.thread_shell_feature(vol, anatomy.phi_bone, plan, 0, params)
    assert out["f5_thread_hu"] == 250
    assert out["f5_bone_coverage"] == 1
    assert out["f5_valid_coverage"] == 0.4


def test_labels_roundtrip_preserve_geometry_and_overlap():
    vol, anatomy, plan = _context()
    with tempfile.TemporaryDirectory() as folder:
        destination = Path(folder) / "regions"
        info = export_region_labels(vol, anatomy, plan, destination)
        packed = sitk.ReadImage(str(destination / "regions.mha"))
        assert packed.GetSize() == vol.to_sitk().GetSize()
        assert packed.GetSpacing() == vol.to_sitk().GetSpacing()
        assert packed.GetOrigin() == vol.to_sitk().GetOrigin()
        assert packed.GetDirection() == vol.to_sitk().GetDirection()
        bits = sitk.GetArrayFromImage(packed)
        for number in range(1, 7):
            single = sitk.GetArrayFromImage(sitk.ReadImage(str(destination / ("f%d.mha" % number))))
            assert np.array_equal(single > 0, (bits & (1 << (number-1))) > 0)
        assert np.any((bits & 8 > 0) & (bits & 4 > 0))  # F4 and F3 coexist.
        assert info["params_fingerprint"] == parameter_fingerprint(load_params())
        disk = json.loads((destination / "regions.json").read_text(encoding="utf-8"))
        assert disk == info and disk["feature_version"] == extract_features(vol, anatomy, plan)["feature_version"]
        _raises(lambda: export_region_labels(vol, anatomy, plan, destination), "exists")


def test_labels_rotated_anisotropic_and_atomic_failure():
    from tests.test_features_body import _fixture
    vol, bone, roi = _fixture()
    ct = vol.to_sitk()
    theta = np.deg2rad(15)
    rot = np.array([[np.cos(theta), -np.sin(theta), 0],
                    [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
    for img in (ct, bone, roi):
        img.SetSpacing((0.5, 0.6, 0.7))
        img.SetDirection(tuple(rot.ravel()))
    vol = Volume.from_sitk(ct)
    with patch("planning.feature_pipeline.localize_pedicles", return_value=PedicleResult("not_found")):
        anatomy = prepare_anatomy(vol, bone, body_roi=roi)
    entry = vol.geom.index_to_world([[30, 35, 30]])[0]
    plan = Plan(entry, rot @ np.array([0, -1, 0]), 6, 4, 2, side="L")
    out = extract_features(vol, anatomy, plan)
    assert out["geometry_status"] == "indeterminate" and "canal_unavailable" in out["qc_flags"]
    with tempfile.TemporaryDirectory() as folder:
        dest = Path(folder) / "rotated"
        export_region_labels(vol, anatomy, plan, dest)
        image = sitk.ReadImage(str(dest / "f4.mha"))
        assert np.allclose(image.GetDirection(), ct.GetDirection(), atol=1e-12)
        assert image.GetSpacing() == ct.GetSpacing()
        assert np.array_equal(sitk.GetArrayFromImage(image), sitk.GetArrayFromImage(anatomy.body_region.mask))
        failed = Path(folder) / "failed"
        with patch("planning.region_export.sitk.WriteImage", side_effect=OSError("simulated")):
            try:
                export_region_labels(vol, anatomy, plan, failed)
            except OSError:
                pass
            else:
                raise AssertionError("write error ignored")
        assert not failed.exists() and sorted(p.name for p in Path(folder).iterdir()) == ["rotated"]


def test_unified_resolution_rotation_and_age():
    from planning.anatomy.pedicle import PedicleSide
    results = []
    theta = np.deg2rad(15)
    rot = np.array([[1, 0, 0], [0, np.cos(theta), -np.sin(theta)],
                    [0, np.sin(theta), np.cos(theta)]])
    for spacing, rotation in ((0.5, np.eye(3)), (1., np.eye(3)), (0.5, rot)):
        mask = phantoms.sphere_mask(12, spacing, 15)
        ct = phantoms.analytic_ct(lambda p: np.full(p.shape[:-1], 300.), spacing, 15)
        for image in (mask, ct):
            image.SetOrigin(tuple(rotation @ np.array(image.GetOrigin())))
            image.SetDirection(tuple(rotation.ravel()))
        vol = Volume.from_sitk(ct)
        axis = rotation @ np.array([0.6, 0.8, 0.])
        side = PedicleSide("+u", "left", status="ok", isthmus_center=np.zeros(3),
                           axis=axis, width_inscribed_outer=7,
                           junction_profile=np.array([[-2, 10], [0, 10], [2, 10], [4, 50], [6, 90]]))
        ped = PedicleResult("partial", sides={"+u": side})
        with patch("planning.feature_pipeline.localize_pedicles", return_value=ped):
            anatomy = prepare_anatomy(vol, mask, body_roi=mask)
        plan = Plan(-10*axis, axis, 20, 4, 2, side="L")
        out = extract_features(vol, anatomy, plan, age=61)
        results.append(out)
        assert out["f10_age"] == 61
        for key in ("f1_entry_hu", "f2_transition_hu", "f3_tip_hu", "f4_body_hu", "f5_thread_hu"):
            assert abs(out[key]-300) < 1e-8, (spacing, key, out[key])
        assert out["f6_cv"] < 1e-8
        assert abs(out["f7_insert_len_mm"]-20) < 1e-8
    assert results[0]["f8_fill_ratio"] == results[1]["f8_fill_ratio"]


def test_labels_membership_matches_axial_definition():
    vol, anatomy, old = _context()
    # Deep inside the body: a short screw makes entry and tip regions overlap.
    plan = Plan(old.entry+32*old.axis, old.axis, 2, 4, 2, side=old.side)
    with tempfile.TemporaryDirectory() as folder:
        dest = Path(folder)/"overlap"
        export_region_labels(vol, anatomy, plan, dest)
        label = sitk.GetArrayFromImage(sitk.ReadImage(str(dest/"regions.mha")))
        assert np.any((label & 1 > 0) & (label & 4 > 0))
        k, j, i = np.nonzero(label & 1)
        world = vol.geom.index_to_world(np.column_stack((i, j, k)))
        rel = world-plan.entry
        t = rel @ plan.axis
        r = np.linalg.norm(rel-t[:, None]*plan.axis, axis=1)
        assert t.min() >= -1e-8 and t.max() <= 2+1e-8
        assert r.max() <= 3+1e-8
        assert np.all(anatomy.phi_bone.query(world) < 0)


def test_default_parameter_file_reload_and_stale_rejection():
    from planning import params as module
    vol, anatomy, plan = _context()
    original = load_params()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/"params.json"
        path.write_text(json.dumps(original), encoding="utf-8")
        with patch.object(module, "DEFAULT_PARAMS_PATH", path):
            assert parameter_fingerprint() == anatomy.params_fingerprint
            original["sampling"]["dt_mm"] = 0.4
            path.write_text(json.dumps(original), encoding="utf-8")
            assert parameter_fingerprint() != anatomy.params_fingerprint
            _raises(lambda: extract_features(vol, anatomy, plan), "prepare_anatomy")


def test_unicode_export_path_and_readback():
    from planning.image_io import read_mha
    vol, anatomy, plan = _context()
    with tempfile.TemporaryDirectory() as folder:
        dest = Path(folder)/"中文路径"/"分区"
        export_region_labels(vol, anatomy, plan, dest)
        body = read_mha(dest/"f4.mha")
        assert body.GetSpacing() == tuple(vol.geom.spacing)
        assert np.array_equal(sitk.GetArrayFromImage(body), sitk.GetArrayFromImage(anatomy.body_region.mask))
        assert json.loads((dest/"regions.json").read_text(encoding="utf-8"))["schema_version"] == 1



