"""Synthetic oblique bridge with an attached bone lobe and a lateral centroid jump."""
import numpy as np
import SimpleITK as sitk
from planning.anatomy.frames import FrameImage
from planning.anatomy.pedicle import _sweep, _fit_axis
from planning.anatomy.initial_support import select_support
from planning.coords import CTGeometry


def test_oblique_bridge_excludes_join_and_kink():
    spacing=.5
    rr,cc=np.indices((47,61))
    center=10
    cube=np.zeros((47,21,61),np.uint8)
    for j in range(cube.shape[1]):
        along=j-center
        x=30+along+(5 if along>=3 else 0)
        section=(cc-x)**2+(rr-23)**2<=36
        if along<=-3:
            section |= (cc>=x)&(cc<=x+13)&(abs(rr-23)<=4)
        cube[:,j,:]=section
    img=sitk.GetImageFromArray(cube)
    img.SetSpacing([spacing]*3)
    frame=FrameImage(cube,CTGeometry.from_sitk(img),np.zeros(3),np.eye(3),spacing)
    s,areas,cents,_=_sweep(frame,1.,0.,0.,False,20.)
    scan=np.array([0.,1.,0.])
    idx,log=select_support(s,areas,cents,center,scan,True)
    decisions={r["offset_mm"]:r["decision"] for r in log["planes"]}
    assert idx==list(range(center-2,center+3))
    assert log["support_span_mm"]==2. and log["supported"]
    assert decisions[-1.5]=="area_change" and decisions[1.5]=="transverse_trend"
    assert decisions[-2.] == decisions[2.] == "beyond_first_rejection"
    assert np.allclose(_fit_axis(cents[idx],scan),np.array([1.,1.,0.])/np.sqrt(2))
    area_idx,_=select_support(s,areas,cents,center,scan,False)
    assert center+3 in area_idx


def test_support_requires_bilateral_span():
    s=np.arange(-2.,2.25,.5)
    c=np.column_stack((s*0,s,s*0))
    for valid in ((s>=0), (abs(s)<=.5)):
        a=np.where(valid,100.,200.)
        idx,log=select_support(s,a,c,4,np.array([0.,1.,0.]),True)
        assert not idx and not log["supported"]

