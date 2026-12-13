"""Exploratory first-round check using only the geometry of the automatic AP sweep."""
import csv
import json
from pathlib import Path
import numpy as np
import SimpleITK as sitk
from planning.anatomy import pedicle as loc
from planning.anatomy.frames import orthonormal_frame, resample_to_frame
from planning.image_io import read_mha
from planning.public_reference import side_masks


def main():
    out=Path(__file__).resolve().parent
    base=json.loads((out/"audit.json").read_text())
    with (out/"initial_fit_planes.csv").open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    centers=np.array([json.loads(r["center_lps"]) for r in rows])
    areas=np.array([float(r["area_mm2"]) for r in rows])
    offsets=np.array([float(r["offset_mm"]) for r in rows])
    k=int(np.flatnonzero(offsets==0)[0])
    bone=read_mha(Path("result/public_ct_release_20261121/LumASe_101002964255_L3/input/whole.mha"))
    world=loc._world_aligned(bone,.5)
    canal,n=loc._find_canal(world,30.)
    fr=loc._vertebra_frame(world,canal,n)
    p=np.array(base["initial_center_lps"])
    ref_axis=np.array(base["reference_axis"])
    labels=sitk.ReadImage("public_ct_cache/LumASe/L1-L5FineSegMix-663case/101002964255_L3_seg.nii.gz")
    public=side_masks(labels,3,7)[0]["right"]
    trials=[]
    for percent in (10,20,30):
        # Use the contiguous neighbourhood of the central section, without public labels.
        eligible=abs(areas/areas[k]-1)<=percent/100
        lo=hi=k
        while lo>0 and eligible[lo-1]:
            lo-=1
        while hi<len(rows)-1 and eligible[hi+1]:
            hi+=1
        if hi-lo<2:
            raise ValueError("insufficient support")
        d=loc._fit_axis(centers[lo:hi+1],fr.ap)
        axes=orthonormal_frame(d,fr.lr)
        def cut(im):
            return resample_to_frame(im,p,axes,(30.,24.,30.),.5)
        f=cut(bone)
        s,a,c,parts=loc._sweep(f,1.,0.,0.,False,15.)
        j,reason=loc._isthmus_index(s,a,(-8.,8.))
        item=dict(band_percent=percent,initial_support_mm=[offsets[lo],offsets[hi]],
                  initial_axis_error_deg=loc._angle_deg(d,ref_axis),reason=reason)
        if j is not None:
            m=parts[j]
            truth=cut(public).array[:,j,:].astype(bool)
            item.update(clipped=loc._touches_edge(m),right_fraction=float(truth[m].mean()),
                        right_recall=(m&truth).sum()/float(truth.sum()),offset_mm=s[j])
        trials.append(item)
    print(json.dumps(trials,indent=2))
    (out/"area_band_probe.json").write_text(json.dumps(trials,indent=2))


if __name__=="__main__":
    main()

