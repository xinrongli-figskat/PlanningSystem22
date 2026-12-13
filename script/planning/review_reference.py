"""Compare independent annotations to one locally generated review directory.

python -m planning.review_reference REVIEW_DIR reference.json
Use the exact CT crop and immutable fingerprint from the region manifest.
Reference coordinates are physical LPS mm. The optional manual final F4 mask
must already be trabecular bone, and is measured directly without erosion.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import SimpleITK as sitk
from .image_io import read_mha
from .anatomy.body import same_image_geometry


def compare(folder, reference_path):
    ref=json.loads(reference_path.read_text(encoding="utf-8-sig"))
    meta=json.loads((folder/"archived"/"regions.json").read_text(encoding="utf-8"))
    results=json.loads((folder/"comparison.json").read_text(encoding="utf-8"))
    if ref.get("reference_ct_fingerprint") != meta["reference_ct_fingerprint"]:
        raise ValueError("reference must identify the same CT crop")
    report={}
    for side in ("left","right"):
        truth=ref.get(side)
        measured=results["sides"].get(side)
        if truth is None or not measured or measured["status"]!="ok":
            report[side]={"status":"pending_reference" if truth is None else "automatic_localization_failed"}
            continue
        axis=np.asarray(truth["axis"],float)
        center=np.asarray(truth["center_lps_mm"],float)
        width=float(truth["width_mm"])
        if (axis.shape!=(3,) or center.shape!=(3,) or not np.isfinite(center).all()
                or not np.isfinite(axis).all() or np.linalg.norm(axis)<1e-8
                or not np.isfinite(width) or width<=0):
            raise ValueError("invalid reference geometry")
        angle=float(np.degrees(np.arccos(np.clip(abs(np.dot(axis/np.linalg.norm(axis),measured["axis"])),0,1))))
        error=abs(width-measured["width_mm"])
        report[side]=dict(angle_error_deg=angle,width_error_mm=error,
                          center_error_mm=float(np.linalg.norm(center-measured["center"])),
                          within_numeric_targets=angle<=5 and error<=1,
                          section_reviewed=truth.get("same_isthmus_section") is True)
    hu=results["archived"]["features"]["f4_body_hu"]
    report["f4"]={"auto_available":hu is not None,"reference_status":"pending_reference"}
    if ref.get("final_trabecular_mask"):
        mask=read_mha(reference_path.parent/ref["final_trabecular_mask"])
        ct=read_mha(folder/"ct.mha")
        if not same_image_geometry(mask,ct):raise ValueError("manual ROI grid mismatch")
        values=sitk.GetArrayFromImage(ct)[sitk.GetArrayFromImage(mask)>0]
        if not values.size or not np.isfinite(values).all():raise ValueError("invalid manual ROI")
        manual=float(values.mean())
        report["f4"].update(reference_status="measured",manual_hu=manual)
        if hu is not None:
            diff=abs(hu-manual)
            report["f4"].update(absolute_hu_error=diff,
                                relative_error=None if abs(manual)<1 else diff/abs(manual),
                                overlay_reviewed=ref.get("f4_overlay_accepted") is True)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("reference",type=Path)
    args=parser.parse_args()
    print(json.dumps(compare(args.folder,args.reference),indent=2,allow_nan=False))
