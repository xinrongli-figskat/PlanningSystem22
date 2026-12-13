"""Create a synthetic legacy four-item PKL and a CT-bound reference pose.

From script/: ../runtime/python.exe -m tests.optimizer_phantom --out ../result/phantom
"""
import argparse
import json
import pickle
from pathlib import Path

from planning.coords import Volume
from planning.feature_pipeline import volume_fingerprint
from tests import phantoms


def make_fixture(folder):
    import pyvista as pv
    from planning._sitk2vtk import sitk2vtk

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    mask, ct = phantoms.vertebra_phantom()
    surface = pv.wrap(sitk2vtk(mask)).contour([0.5])
    axis = phantoms.pedicle_direction(-1)
    # Posterior lamina ends at y=16; the last foreground center is at 16.
    entry = phantoms.ISTHMUS[-1] + axis * ((16.25 - phantoms.ISTHMUS[-1][1]) / axis[1])
    length, diameter = 45., 5.5
    screw = pv.Cylinder(direction=(0., 1., 0.), height=length, radius=diameter/2)
    with (folder / "phantom.pkl").open("xb") as f:
        pickle.dump([ct, surface, ["synthetic"], screw], f)
    pose = dict(schema_version=1, coordinate_system="LPS_mm",
                reference_ct_fingerprint=volume_fingerprint(Volume.from_sitk(ct)),
                case_id="Phantom", screw_id="Right", pose_kind="phantom",
                image_basis="synthetic", source="synthetic", level="T12", side="R",
                entry_world=entry.tolist(), axis=axis.tolist(), length=length,
                outer_diameter=diameter, inner_diameter=3.5)
    (folder / "pose.json").write_text(json.dumps(pose, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    make_fixture(parser.parse_args().out)
