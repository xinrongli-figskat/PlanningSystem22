"""F4 physical-space regions and density, independent of GUI and patients."""
import numpy as np
import SimpleITK as sitk

from planning import features as F
from planning.anatomy import body
from planning.coords import Volume
from planning.params import load_params
from tests.test_anatomy import _pedicles
from tests import phantoms


def _fixture():
    spacing = 0.5
    z, y, x = np.meshgrid(np.arange(60), np.arange(100), np.arange(60), indexing="ij")
    x, y, z = x * spacing - 14.75, y * spacing - 29.75, z * spacing - 14.75
    vb = (abs(x) < 10) & (y > -25) & (y < -5) & (abs(z) < 10)
    posterior = (abs(x) < 4) & (y > 0) & (y < 10) & (abs(z) < 4)
    core = (abs(x) < 8) & (y > -23) & (y < -7) & (abs(z) < 8)
    hu = np.where(core, 200.0, np.where(vb | posterior, 1200.0, -100.0))

    def image(array):
        img = sitk.GetImageFromArray(array)
        img.SetOrigin((-14.75, -29.75, -14.75))
        img.SetSpacing((spacing,) * 3)
        return img

    return Volume.from_sitk(image(hu)), image((vb | posterior).astype(np.uint8)), image(vb.astype(np.uint8))


POINTS = np.array([[-6, -5, 0], [6, -5, 0]], dtype=float)
ANTERIOR = np.array([0, -1, 0], dtype=float)


def test_body_density_volume_and_posterior_exclusion():
    vol, bone, _ = _fixture()
    region = body.prepare_body_region(vol, bone, POINTS, ANTERIOR)
    result = F.body_feature(vol, region)
    assert abs(result["f4_body_hu"] - 200) <= 3, result
    assert abs(result["f4_volume_mm3"] / (14 ** 3) - 1) <= 0.10, result
    assert region.source == "junction_plane"
    k, j, i = np.nonzero(sitk.GetArrayFromImage(region.mask))
    points = vol.geom.index_to_world(np.column_stack((i, j, k)))
    assert np.all(points[:, 1] < -5)
    assert region.flags == [], region.flags


def test_body_manual_roi_and_missing_junction():
    vol, bone, manual = _fixture()
    region = body.prepare_body_region(vol, bone, body_roi=manual)
    assert region.source == "manual_body_roi"
    assert abs(F.body_feature(vol, region)["f4_body_hu"] - 200) <= 3
    for points in (None, POINTS[:1], np.full((2, 3), np.nan)):
        region = body.prepare_body_region(vol, bone, points, ANTERIOR)
        assert "body_junction_unavailable" in region.flags
        assert np.isnan(F.body_feature(vol, region)["f4_body_hu"])


def test_body_rotated_frame_preserves_region():
    vol, bone, _ = _fixture()
    angle = np.deg2rad(23)
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                         [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    shift = np.array([12, -7, 3])
    base = body.prepare_body_region(vol, bone, POINTS, ANTERIOR)
    ct = vol.to_sitk()
    for img in (ct, bone):
        img.SetOrigin(tuple(rotation @ np.array(img.GetOrigin()) + shift))
        img.SetDirection(tuple(rotation.ravel()))
    rotated_volume = Volume.from_sitk(ct)
    rotated = body.prepare_body_region(rotated_volume, bone, POINTS @ rotation.T + shift,
                                      rotation @ ANTERIOR)
    assert np.array_equal(sitk.GetArrayFromImage(base.mask), sitk.GetArrayFromImage(rotated.mask))
    assert abs(F.body_feature(rotated_volume, rotated)["f4_body_hu"] - 200) <= 3


def test_body_geometry_alignment_and_wrong_ct():
    vol, bone, manual = _fixture()
    cropped = manual[4:-4, 4:-4, 4:-4]
    a = body.prepare_body_region(vol, bone, body_roi=manual)
    b = body.prepare_body_region(vol, bone, body_roi=cropped)
    assert np.array_equal(sitk.GetArrayFromImage(a.mask), sitk.GetArrayFromImage(b.mask))
    assert "body_roi_resampled" in b.flags
    far = sitk.Image(manual)
    far.SetOrigin((1000, 1000, 1000))
    try:
        body.prepare_body_region(vol, bone, body_roi=far)
    except ValueError as error:
        assert "overlap" in str(error)
    else:
        raise AssertionError("disjoint ROI accepted")
    wrong = vol.to_sitk()
    wrong.SetOrigin((1, 2, 3))
    try:
        F.body_feature(Volume.from_sitk(wrong), a)
    except ValueError as error:
        assert "geometry" in str(error)
    else:
        raise AssertionError("region used with another CT grid")


def test_body_empty_eroded_and_nonfinite_hu():
    vol, bone, _ = _fixture()
    empty = bone * 0
    region = body.prepare_body_region(vol, empty, POINTS, ANTERIOR)
    assert "empty_bone_mask" in region.flags
    assert F.body_feature(vol, region)["f4_n"] == 0
    params = load_params()
    params["f4"]["cortical_margin_mm"] = 100
    region = body.prepare_body_region(vol, bone, POINTS, ANTERIOR, params=params)
    assert "empty_body_region" in region.flags
    region = body.prepare_body_region(vol, bone, POINTS, ANTERIOR)
    vol.array[sitk.GetArrayFromImage(region.mask) > 0] = np.nan
    flags = []
    out = F.body_feature(vol, region, flags=flags)
    assert np.isnan(out["f4_body_hu"]) and out["f4_n"] == 0
    assert "f4_invalid_hu" in flags and "f4_few_points" in flags


def test_body_from_existing_pedicle_pipeline():
    mask, ct = phantoms.vertebra_phantom()
    vol = Volume.from_sitk(ct)
    region = body.body_region_from_pedicles(vol, _pedicles())
    out = F.body_feature(vol, region)
    assert out["f4_n"] > 50 and abs(out["f4_body_hu"] - 250) <= 3, (out, region.flags)
    assert region.plane_origin is not None


def test_body_anisotropic_depth_and_image_boundary():
    shape = (16, 24, 32)
    ct = sitk.GetImageFromArray(np.full(shape, 200.0))
    ct.SetSpacing((0.5, 1.0, 2.0))
    bone = sitk.GetImageFromArray(np.ones(shape, dtype=np.uint8))
    bone.CopyInformation(ct)
    vol = Volume.from_sitk(ct)
    region = body.prepare_body_region(vol, bone, body_roi=bone)
    # Expected distance to the nearest padded background voxel centre in mm.
    k, j, i = np.indices(shape)
    depth = np.minimum.reduce([(i + 1) * 0.5, (32 - i) * 0.5,
                               (j + 1) * 1.0, (24 - j) * 1.0,
                               (k + 1) * 2.0, (16 - k) * 2.0])
    expected = depth > 3.0
    assert np.array_equal(sitk.GetArrayFromImage(region.mask) > 0, expected)
    assert "bone_touches_image_boundary" in region.flags
    out = F.body_feature(vol, region)
    assert out["f4_volume_mm3"] == expected.sum() * 0.5 * 1.0 * 2.0
    assert abs(out["f4_body_hu"] - 200) < 1e-8


def test_body_invalid_axis_and_margin():
    vol, bone, _ = _fixture()
    for axis in (None, [0, 0, 0], [0, np.nan, 0]):
        region = body.prepare_body_region(vol, bone, POINTS, axis)
        assert "body_axis_unavailable" in region.flags
        assert np.isnan(F.body_feature(vol, region)["f4_body_hu"])
    for margin in (-1, np.nan, np.inf):
        params = load_params()
        params["f4"]["cortical_margin_mm"] = margin
        try:
            body.prepare_body_region(vol, bone, POINTS, ANTERIOR, params=params)
        except ValueError as error:
            assert "cortical_margin_mm" in str(error)
        else:
            raise AssertionError("invalid margin accepted")
