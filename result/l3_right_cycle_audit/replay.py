"""Replay the archived LumASe L3 right diagnostic run, from the project root."""
import csv
import json
from pathlib import Path
import numpy as np
import SimpleITK as sitk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from planning.anatomy import pedicle as loc
from planning.anatomy.frames import orthonormal_frame, resample_to_frame
from planning.public_reference import side_masks
from planning.anatomy.body import same_image_geometry
from planning.image_io import read_mha

root = Path("result/public_ct_release_20261121/LumASe_101002964255_L3")
out = Path(__file__).resolve().parent
inputs = Path("public_ct_cache/LumASe/L1-L5FineSegMix-663case")
def load(path):
    return json.loads(path.read_text(encoding="utf-8"))
def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")

def replay():
    labels = sitk.ReadImage(str(inputs/"101002964255_L3_seg.nii.gz"))
    ct = sitk.ReadImage(str(inputs/"101002964255_L3.nii.gz"))
    bone = read_mha(root/"input/whole.mha")
    assert same_image_geometry(bone,labels) and same_image_geometry(bone,ct)
    assert np.array_equal(sitk.GetArrayFromImage(bone),sitk.GetArrayFromImage(labels)>0)
    right = side_masks(labels,3,7)[0]["right"]
    ref = load(root/"derived/reference.json")["right"]
    assert ref["offset_status"] == "ok"
    trace=[e for e in load(root/"reference_initial_trace.json") if e['side']=='right']
    raws=[e for e in trace if e['reason']=='refit_before_damping']
    cand=[e for e in trace if e['reason']=='candidate']
    w=loc._world_aligned(bone,.5)
    canal,n=loc._find_canal(w,30.)
    fr=loc._vertebra_frame(w,canal,n)
    p=np.array(ref['center'])
    axis=np.array(ref['axis'])
    axis/=np.linalg.norm(axis)
    previous=None
    summaries,sections,states,fits=[],[],[],[]
    fig,panels=plt.subplots(3,3,figsize=(11,10))
    for saved,proposed in zip(cand,raws):
        it=saved['iteration']
        axes=orthonormal_frame(axis,fr.lr)
        def frame(im,interpolator=sitk.sitkNearestNeighbor):
            return resample_to_frame(im,p,axes,(30.,24.,30.),.5,interpolator)
        f=frame(bone)
        s,areas,centers,comps=loc._sweep(f,1.,0.,0.,False,15.)
        j,_=loc._isthmus_index(s,areas,(-8.,8.))
        assert j is not None and not loc._touches_edge(comps[j])
        np.testing.assert_allclose(centers[j],saved['center'],rtol=0,atol=1e-8)
        np.testing.assert_allclose(axis,saved['axis'],rtol=0,atol=1e-8)
        y=frame(labels).array.astype(int)
        truth=frame(right).array>0
        assert np.array_equal(y>0,f.array>0)
        full,restricted={},{}
        current=[]
        for k in np.flatnonzero(abs(s-s[j])<=5.):
            ds=float(s[k]-s[j])
            comp=comps[k]
            accepted=comp is not None and not loc._touches_edge(comp)
            if comp is None:
                continue
            counts=np.bincount(y[:,k,:][comp],minlength=8)
            sub=truth[:,k,:]&comp
            rr,cc=np.nonzero(sub)
            pub_center=f.geom.index_to_world([[cc.mean(),k,rr.mean()]])[0] if len(rr) else None
            if accepted:
                full[ds]=centers[k]
                if pub_center is not None:
                    restricted[ds]=pub_center
            row=dict(iteration=it,offset_mm=ds,accepted=accepted,area_mm2=areas[k],
                     public_fraction=float(sub.sum()/comp.sum()),body_fraction=float(counts[7]/comp.sum()),
                     label2_fraction=float(counts[2]/comp.sum()),counts=counts.tolist(),
                     center_lps=centers[k].tolist(),public_center_lps=pub_center.tolist() if pub_center is not None else None,
                     center_shift_mm=float(np.linalg.norm(centers[k]-pub_center)) if pub_center is not None else None)
            current.append(row)
            sections.append(row)
        def fit(points,offsets):
            return loc._fit_axis(np.array([points[k] for k in sorted(offsets)]),fr.ap)
        new=fit(full,full)
        np.testing.assert_allclose(new,proposed['axis'],rtol=0,atol=1e-8)
        np.testing.assert_allclose(loc._angle_deg(axis,new),proposed['residual_deg'],rtol=0,atol=1e-7)
        fits.append((full,restricted))
        turn=new-axis
        reversing=previous is not None and previous@turn<0
        accepted_axis=axis+.5*turn if reversing else new
        accepted_axis=accepted_axis/np.linalg.norm(accepted_axis)
        accepted_center=.5*(p+centers[j]) if reversing else centers[j].copy()
        states.append((accepted_center,accepted_axis))
        same=sorted(full.keys() & restricted.keys())
        keyrow=next(x for x in current if x['offset_mm']==0)
        summaries.append(dict(iteration=it,selected_offset_mm=float(s[j]),central_public_fraction=keyrow["public_fraction"],
             accepted_offsets=sorted(full),input_axis=axis.tolist(),raw_axis=new.tolist(),committed_axis=accepted_axis.tolist(),
             committed_center=accepted_center.tolist(),reversed=bool(reversing),residual_deg=proposed['residual_deg'],
             committed_motion_deg=loc._angle_deg(axis,accepted_axis),
             raw_reference_deg=loc._angle_deg(new,np.array(ref['axis'])),
             matched_full_reference_deg=loc._angle_deg(fit(full,same),np.array(ref['axis'])),
             matched_label_only_reference_deg=loc._angle_deg(fit(restricted,same),np.array(ref['axis']))))
        if it in (1,10,11):
            view=frame(ct,sitk.sitkLinear).array
            chosen=[min(full),0.,max(full)]
            for ax,offset in zip(panels[(1,10,11).index(it)],chosen):
                k=int(j+round(offset/.5))
                mask=comps[k]
                ax.imshow(view[:,k,:],origin="lower",cmap="gray",vmin=-150,vmax=850)
                sub=truth[:,k,:]
                for a,col in ((mask,"cyan"),(sub,"orange")):
                    if a.any() and not a.all():
                        ax.contour(a,levels=[.5],colors=col,linewidths=1)
                rr,cc=np.nonzero(mask)
                ax.plot(cc.mean(),rr.mean(),'c+')
                rr,cc=np.nonzero(sub & mask)
                if len(rr): ax.plot(cc.mean(),rr.mean(),color="orange",marker="x")
                ax.set_title(f"Iteration {it} | offset {offset:+.1f} mm")
                ax.axis("off")
        previous=turn
        axis,p=accepted_axis,accepted_center
    assert len(states)==11 and loc._two_cycle(states[-6:],.5,.2)
    # Counterfactuals on unchanged production planes, holding slice membership fixed across states.
    pair={}
    common=sorted(fits[-1][0].keys() & fits[-2][0].keys())
    for key,off in (("common_offsets",common),("central_2mm",[k for k in common if abs(k)<=2])):
        pair[key]={"offsets":off}
        for i in (-2,-1):
            full,restricted=fits[i]
            ids=[k for k in off if k in restricted]
            pair[key][str(12+i)]={"whole_reference_deg":loc._angle_deg(fit(full,ids),np.array(ref['axis'])),
                                "label_only_reference_deg":loc._angle_deg(fit(restricted,ids),np.array(ref['axis']))}
        pair[key]["whole_interfit_deg"]=loc._angle_deg(fit(fits[-2][0],off),fit(fits[-1][0],off))
    pair["two_inputs_angle_deg"]=loc._angle_deg(np.array(summaries[-2]["input_axis"]),np.array(summaries[-1]["input_axis"]))
    pair["raw_interfit_angle_deg"]=loc._angle_deg(np.array(summaries[-2]["raw_axis"]),np.array(summaries[-1]["raw_axis"]))
    pair["repeat_center_mm"]=float(np.linalg.norm(states[-1][0]-states[-3][0]))
    pair["repeat_axis_deg"]=loc._angle_deg(states[-1][1],states[-3][1])
    fig.suptitle("Whole-bone component and centroid (cyan) | public right pedicle and intersected centroid (orange)")
    fig.tight_layout()
    fig.savefig(out/"planes.png",dpi=135)
    plt.close(fig)
    dump(out/"replay.json",dict(iterations=summaries,pair=pair))
    with (out/"sections.csv").open("w",newline="",encoding="utf-8-sig") as h:
        writer=csv.DictWriter(h,fieldnames=sections[0]);writer.writeheader();writer.writerows(sections)
    print(json.dumps(pair,indent=2))
    for i in (0,9,10):
        a=summaries[i]
        print(i+1,a['central_public_fraction'],a['accepted_offsets'],a['matched_full_reference_deg'],a['matched_label_only_reference_deg'])
if __name__=="__main__":
    replay()

