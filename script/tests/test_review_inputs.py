"""Regression checks for the Qt scene / CLI manifest boundary."""
from pathlib import Path
import tempfile

import numpy as np
import SimpleITK as sitk

from funcs.review_inputs import stage_request
from funcs.sitk2vtk import sitk2vtk
from planning.batch_inputs import read_ct, read_mask, load_pose
from planning.coords import Volume
from planning.feature_pipeline import volume_fingerprint
from planning.image_io import write_mha
from planning.screw_review import read_json


def test_scene_snapshot_preserves_oblique_lps_coordinates_and_hu():
    image = sitk.GetImageFromArray(np.arange(60, dtype=np.int16).reshape(3,4,5))
    image.SetSpacing((0.6,0.8,1.3))
    image.SetOrigin((12.,-11.,5.))
    image.SetDirection((0.,-1.,0.,1.,0.,0.,0.,0.,1.))
    points = [image.TransformIndexToPhysicalPoint(ijk) for ijk in ((1,1,1),(4,3,2))]
    vtk_image = sitk2vtk(image)
    position = [0.,0.,0.]
    vtk_image.TransformIndexToPhysicalPoint((4,3,2),position)
    assert np.allclose(position,points[1])
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        mask_file = root/"mask.mha"
        write_mha(image>=0,mask_file)
        opts = dict(bone_mask=mask_file,case_id="Test",screw_id="S",level="T8",side="L",
                    endpoints=points,operator="Operator",diameter=4.,inner_diameter=None)
        path, package = stage_request(root,image=image,values=opts)
        spec = read_json(path)
        ct,_ = read_ct(Path(spec["ct_path"]))
        assert np.array_equal(sitk.GetArrayFromImage(ct),sitk.GetArrayFromImage(image))
        assert read_mask(Path(spec["bone_mask"]),ct).GetDirection()==image.GetDirection()
        pose, source = load_pose(Path(spec["pose_file"]),spec,volume_fingerprint(Volume.from_sitk(ct)))
        assert np.allclose(pose.entry,points[0]) and np.allclose(pose.tip,points[1])
        assert source == "manual" and spec["pose_kind"]=="candidate"
        assert stage_request(root,image=image,values=opts)[1]==package
        assert stage_request(root,image=image+1,values=opts)[1]!=package
        changed = dict(opts, diameter=5.)
        assert stage_request(root,image=image,values=changed)[1]!=package

