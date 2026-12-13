"""One-factor diagnostic: replay L3 with the original and a shorter fit interval."""
from pathlib import Path
from unittest.mock import patch
import json
import numpy as np
from planning.anatomy import pedicle as loc
from planning.coords import Volume
from planning.feature_pipeline import prepare_anatomy
from planning.public_trial import read, TrialTrace
from planning.public_reference import angle

root=Path("result/public_ct_release_20261121/LumASe_101002964255_L3")
ct=read(Path("public_ct_cache/LumASe/L1-L5FineSegMix-663case/101002964255_L3.nii.gz"))
v=Volume.from_sitk(ct)
bone=read(root/"input/whole.mha")
refs=json.loads((root/"derived/reference.json").read_text())
original=loc._axis_from_centroids
results={}
for half in (5.,2.):
    def diagnostic(s,centers,j,half_window,orient):
        return original(s,centers,j,half,orient)
    trace=TrialTrace()
    with patch.object(loc,"_axis_from_centroids",diagnostic):
        anatomy=prepare_anatomy(v,bone,trace=trace,diagnostic_initial=refs)
    side=next(s for s in anatomy.pedicles.sides.values() if s.side_lps=="right")
    results[str(half)]=dict(status=side.status,reason=side.exit_reason,iterations=side.iterations,
        raw_residual_deg=side.last_angle_change_deg,
        last_committed_reference_deg=angle(side.axis,np.array(refs['right']['axis'])),
        last_committed_center_error_mm=float(np.linalg.norm(side.isthmus_center-refs['right']['center'])))
assert results["5.0"]["reason"]=="repeated_two_cycle" and results["5.0"]["iterations"]==11
for half in (5.,2.):
    refinement_calls=[]
    def automatic_fit(s,centers,j,half_window,orient):
        # The refinement frame spans 24 mm; the initial sweep uses the full bone.
        is_refinement=np.array_equal(s,np.arange(-12.,12.25,.5))
        if is_refinement:
            refinement_calls.append(float(s[j]))
        return original(s,centers,j,half if is_refinement else half_window,orient)
    with patch.object(loc,"_axis_from_centroids",automatic_fit):
        anatomy=prepare_anatomy(v,bone)
    right=next(s for s in anatomy.pedicles.sides.values() if s.side_lps=="right")
    results["automatic_"+str(half)]=dict(status=right.status,reason=right.exit_reason,
        iterations=right.iterations,refinement_fit_calls_both_sides=len(refinement_calls))
print(json.dumps(results,indent=2))
Path(__file__).with_suffix(".json").write_text(json.dumps(results,indent=2))

