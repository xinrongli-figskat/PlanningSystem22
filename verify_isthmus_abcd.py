"""Run the frozen, unseeded initialization/refinement trial in the project working directory."""
import argparse
import json
from pathlib import Path
import numpy as np
import SimpleITK as sitk
from planning.anatomy import pedicle as loc
from planning.anatomy.body import same_image_geometry
from planning.anatomy.frames import orthonormal_frame, resample_to_frame
from planning.coords import Volume
from planning.feature_pipeline import prepare_anatomy
from planning.image_io import read_mha
from planning.params import load_params
from planning.public_reference import angle, side_masks
from planning.public_trial import TrialTrace, dump, read

RELEASE=Path("result/public_ct_release_20261121")
HISTORY=Path("result/p234_review_y5x55kcf")
CACHE=Path("public_ct_cache")
PROTOCOL=Path("docs/isthmus_abcd_protocol.json")


class SupportTrace(TrialTrace):
    record_support=True


def first_metrics(events, side, anatomy, public_mask, reference):
    first=next((x for x in events if x["iteration"]==1 and x["reason"]!="refit_before_damping"),None)
    row=dict(first_reason=first["reason"] if first else side.exit_reason,first_complete=False,
             precision=None,recall=None,first_target=None,first_center_error_mm=None,
             initial_axis_error_deg=None,first_refit=any(x["reason"]=="refit_before_damping" and x["iteration"]==1 for x in events))
    initial=next((x for x in events if x["reason"]=="automatic_initial_before_refinement"),None)
    if initial and reference:
        row["initial_axis_error_deg"]=angle(initial["axis"],reference["axis"])
    if first is None or first["reason"]!="candidate":
        if public_mask is not None:
            row["first_target"]=False
        return row
    row["first_complete"]=not first["clipped"]
    row["first_reason"]="complete" if row["first_complete"] else "isthmus_contour_truncated"
    if public_mask is None:
        return row
    origin=np.array(initial["center"])
    axes=orthonormal_frame(np.array(initial["axis"]),anatomy.pedicles.frame.lr)
    def cut(im,width):
        return resample_to_frame(im,origin,axes,(width,24.,width),.5)
    frame=cut(anatomy.bone_mask,30.)
    offsets,areas,centers,parts=loc._sweep(frame,1.,0.,0.,False,15.)
    j,reason=loc._isthmus_index(offsets,areas,(-8.,8.))
    assert reason is None
    np.testing.assert_allclose(centers[j],first["center"],rtol=0,atol=1e-7)
    subset=parts[j]
    assert loc._touches_edge(subset)==first["clipped"]
    target=cut(public_mask,30.).array[:,j,:]>0
    hits=int((subset&target).sum())
    # All public side voxels fit within this conservative in-plane extent.
    stats=sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(public_mask)
    box=stats.GetBoundingBox(1)
    from itertools import product
    corners=[public_mask.TransformIndexToPhysicalPoint(idx) for idx in
             product(*[(a,a+b-1) for a,b in zip(box[:3],box[3:])])]
    radius=np.linalg.norm(np.array(corners)-origin,axis=1).max()+max(public_mask.GetSpacing())*2
    width=max(30.,2.*np.ceil(radius))
    larger=cut(public_mask,width).array[:,j,:]>0
    start=(larger.shape[0]-target.shape[0])//2
    assert np.array_equal(target,larger[start:start+target.shape[0],start:start+target.shape[1]])
    row.update(precision=hits/int(subset.sum()),recall=hits/int(larger.sum()) if larger.any() else None,
               first_center_error_mm=float(np.linalg.norm(centers[j]-reference["center"])) if reference else None)
    row["first_target"]=bool(row["first_complete"] and row["precision"]>=.9 and (row["recall"] or 0)>=.9)
    return row


def measure_width(bone,ref,params):
    cfg=params["localization"]
    n=np.asarray(ref["plane_normal"])
    sm=loc.smoothed_mask_volume(bone,cfg["width_smooth_sigma_vox"])
    raw=loc.inscribed_width(sm,np.asarray(ref["center"]),orthonormal_frame(n,[1,0,0]))
    if np.isfinite(raw):
        corrected=raw+cfg["width_bias_vox"]*loc.in_plane_voxel_size(bone.GetSpacing(),bone.GetDirection(),n)
        return float(abs(corrected-ref["width_mm"]))


def run_sample(sample,groups,out,release):
    protocol=json.loads(PROTOCOL.read_text(encoding="utf-8"))
    refs={}
    masks={}
    old=json.loads((release/"sides.json").read_text())
    if sample=="historical":
        ct,bone=(read_mha(HISTORY/f) for f in ("ct.mha","bone.mha"))
        historical=json.loads((HISTORY/"comparison.json").read_text())
    else:
        manifest=json.loads((release/"manifest.json").read_text(encoding="utf-8"))
        case=next(c for c in manifest["cases"] if c["dataset"]=="LumASe" and c["level"]==sample)
        folder=release/("_".join(case[k] for k in ("dataset","case","level")))
        ct=read(CACHE/case["ct"])
        bone=read_mha(folder/"input/whole.mha")
        labels=read(CACHE/case["labels"])
        assert same_image_geometry(ct,labels) and np.array_equal(sitk.GetArrayFromImage(bone),sitk.GetArrayFromImage(labels)>0)
        records=json.loads((folder/"derived/reference.json").read_text())
        refs={s:record for s,record in records.items() if record["status"]=="ok"}
        try:
            masks,_=side_masks(labels,3,7)
        except ValueError:
            if refs:
                raise
    assert same_image_geometry(ct,bone)
    v=Volume.from_sitk(ct)
    widths={s:measure_width(bone,ref,load_params()) for s,ref in refs.items()}
    for group in groups:
        path=out/(sample+"_"+group)
        path.mkdir(parents=True,exist_ok=False)
        init,window=protocol["groups"][group]
        params=load_params()
        if group!="A":
            params["localization"].update(initial_support=init,refinement_half_window_mm=window)
        events=SupportTrace()
        anatomy=prepare_anatomy(v,bone,params=params,trace=events)
        assert not any(e["reason"]=="reference_initial_before_refinement" for e in events)
        rows=[]
        by_side={side.side_lps:side for side in anatomy.pedicles.sides.values()}
        for s in ("right","left"):
            if s not in by_side:
                rows.append(dict(sample=sample,group=group,side=s,status="unavailable",
                                 reason=anatomy.pedicles.status,iterations=0,first_target=False,geometry_target=False))
                continue
            side=by_side[s]
            s=side.side_lps
            ref=refs.get(s)
            history=[e for e in events if e["side"]==s]
            support=next((e for e in history if e["reason"]=="initial_support"),{})
            last=next((e for e in reversed(history) if e["reason"]=="refit_before_damping"),{})
            row=dict(sample=sample,group=group,side=s,status=side.status,reason=side.exit_reason,
                     iterations=side.iterations,support_span_mm=support.get("support_span_mm"),
                     residual_deg=side.last_angle_change_deg,displacement_mm=last.get("displacement_mm"),
                     final_axis_error_deg=None,final_center_error_mm=None,geometry_target=None,
                     same_plane_width_error_mm=widths.get(s),own_plane_width_error_mm=None,
                     reference_axes=ref.get("axis_source") if ref else None)
            row.update(first_metrics(history,side,anatomy,masks.get(s),ref))
            if group=="A":
                if sample=="historical":
                    expected=historical["sides"][s]
                else:
                    expected=next(x for x in old if x["level"]==sample and x["side"]==s and x["mode"]=="baseline")
                assert (side.status,side.exit_reason,side.iterations)==(expected["status"],expected["reason"],expected["iterations"])
            if side.status=="ok":
                assert side.last_angle_change_deg<.2 and row["displacement_mm"]<=.5
                if ref:
                    row.update(final_axis_error_deg=angle(side.axis,ref["axis"]),
                               final_center_error_mm=float(np.linalg.norm(side.isthmus_center-ref["center"])),
                               own_plane_width_error_mm=float(abs(side.width_inscribed_outer-ref["width_mm"])))
                    if row["final_axis_error_deg"]>5 or widths[s] is not None:
                        row["geometry_target"]=bool(row["final_axis_error_deg"]<=5 and widths[s] is not None and widths[s]<=1)
            elif ref:
                row["geometry_target"]=False
            rows.append(row)
        assert len(rows)==2
        dump(path/"rows.json",rows)
        dump(path/"trace.json",events)
        dump(path/"inputs.json",dict(params=params,params_hash=anatomy.params_fingerprint,
                                     ct_hash=anatomy.reference_ct_fingerprint,bone_hash=anatomy.bone_fingerprint))
        print(sample,group,[(r["side"],r["first_target"],r["status"],r["reason"],r["iterations"],r["final_axis_error_deg"]) for r in rows],flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--samples",nargs="+",choices=["L3","L1","L5","historical"],default=["L3","L1","L5","historical"])
    cli.add_argument("--groups",nargs="+",choices=["A","B","C","D","area_control"],default=["A","B","C","D","area_control"])
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--release",type=Path,default=RELEASE,help="public CT input and independent reference run")
    args=cli.parse_args()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    for sample in args.samples:
        run_sample(sample,args.groups,args.output,args.release)


if __name__=="__main__":
    main()

