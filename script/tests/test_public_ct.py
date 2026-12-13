"""Physical references and error reporting for the public CT trial."""
import numpy as np
import SimpleITK as sitk
from planning.public_reference import reference_geometry, side_masks, angle
from planning.public_trial import align
from planning.coords import Volume
from planning.feature_pipeline import prepare_anatomy
from planning.params import load_params
from tests.phantoms import vertebra_phantom


def test_public_lps_section_and_cut_end():
    # Array columns and rows both decrease in LPS; slices have unequal spacing.
    idx = np.indices((49,83,101))
    x = 25 - idx[2]*.5
    y = 20.5 - idx[1]*.5
    z = -18 + idx[0]*.75
    a = np.zeros(x.shape,np.uint8)
    a[(y < -13)&(x*x+z*z < 25)]=7
    for cx in (-12.,12.):
        r = 4+.035*y*y
        a[(abs(y)<=10)&((x-cx)**2+z*z<=r*r)] = 3
    im=sitk.GetImageFromArray(a)
    im.SetOrigin((25,20.5,-18))
    im.SetSpacing((.5,.5,.75))
    im.SetDirection((-1,0,0,0,-1,0,0,0,1))
    sides,_=side_masks(im,3,7)
    for name,cx in (("left",12.),("right",-12.)):
        ref=reference_geometry(sides[name])
        assert ref["offset_status"]=="ok"
        assert abs(ref["width_mm"]-8)<.8
        assert np.linalg.norm(np.array(ref["center"])-[cx,0.,0.])<1.1
        assert ref["anterior"][1]<ref["posterior"][1] and angle(ref["axis"],[0,-1,0])<1.
    cut=sitk.RegionOfInterest(sides["left"],[28,83,49],[0,0,0])
    try:
        reference_geometry(cut)
    except ValueError as exc:
        assert "cut by source image" in str(exc)
    else:
        raise AssertionError("cut component accepted")


def test_public_alignment_provenance_and_coverage():
    ct=sitk.Image([11]*3,sitk.sitkInt16)
    seg=sitk.Image([6]*3,sitk.sitkUInt8)
    seg.SetSpacing([2.]*3)
    seg[3,2,1]=3
    out,action=align(seg,ct,True)
    assert out[6,4,2]==3 and "nearest_neighbor" in action
    for known,shift in ((False,0),(True,100)):
        seg.SetOrigin((shift,0,0))
        try:
            align(seg,ct,known)
        except ValueError:
            continue
        raise AssertionError("unverified or non-overlapping grid accepted")


def test_public_seed_only_replaces_requested_side():
    mask,ct=vertebra_phantom()
    v=Volume.from_sitk(ct)
    params=load_params()
    base=prepare_anatomy(v,mask,params=params)
    target=next(s for s in base.pedicles.sides.values() if s.side_lps=="left")
    ops=[]
    seeded=prepare_anatomy(v,mask,params=params,trace=ops.append,
                           diagnostic_initial={"left":dict(center=target.isthmus_center,axis=target.axis)})
    assert [x["side"] for x in ops if x["reason"]=="reference_initial_before_refinement"] == ["left"]
    a,b=[next(s for s in trial.pedicles.sides.values() if s.side_lps=="right") for trial in (base,seeded)]
    assert a.status==b.status and a.iterations==b.iterations and np.allclose(a.axis,b.axis)

