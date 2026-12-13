"""Reproduce the automatic right L3 initialization and first refinement in physical LPS."""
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
from planning.anatomy.body import same_image_geometry
from planning.image_io import read_mha
from planning.public_reference import side_masks
from planning.public_trial import TrialTrace
from planning.params import load_params

OUT = Path(__file__).resolve().parent
CASE = Path("result/public_ct_release_20261121/LumASe_101002964255_L3")
CACHE = Path("public_ct_cache/LumASe/L1-L5FineSegMix-663case")
PARAMS = load_params()["localization"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def metadata(frame, component, label_plane, reference_plane, j):
    rr, cc = np.nonzero(component)
    target = component & reference_plane
    hits = np.count_nonzero(target)
    adjacent = [int(i) for i in np.bincount(label_plane[component], minlength=8)]
    contacts = {name:int(np.count_nonzero(edge)) for name,edge in
                zip(("u_min","u_max","w_min","w_max"),(component[:,0],component[:,-1],component[0],component[-1]))}
    return dict(area_mm2=len(rr)*frame.spacing**2, counts=adjacent, edge_pixels=contacts,
                clipped=loc._touches_edge(component), right_fraction=float(hits/len(rr)),
                right_recall=float(hits/reference_plane.sum()) if reference_plane.any() else None,
                center_lps=frame.geom.index_to_world([[cc.mean(),j,rr.mean()]])[0].tolist())


def mean_on_plane(frame, mask, j):
    rr,cc=np.nonzero(mask)
    return frame.geom.index_to_world([[cc.mean(),j,rr.mean()]])[0]


def write_table(name, rows):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    ct=sitk.ReadImage(str(CACHE/"101002964255_L3.nii.gz"))
    labels=sitk.Cast(sitk.ReadImage(str(CACHE/"101002964255_L3_seg.nii.gz")),sitk.sitkUInt8)
    bone=read_mha(CASE/"input/whole.mha")
    assert same_image_geometry(ct,labels) and same_image_geometry(ct,bone)
    assert np.array_equal(sitk.GetArrayFromImage(bone),sitk.GetArrayFromImage(labels)>0)
    right=side_masks(labels,3,7)[0]["right"]
    ref=read(CASE/"derived/reference.json")["right"]
    assert ref["offset_status"]=="ok"
    target,normal=np.array(ref["center"]),np.array(ref["axis"])
    baseline=[x for x in read(CASE/"baseline_trace.json") if x["side"]=="right"]
    seeded=[x for x in read(CASE/"reference_initial_trace.json") if x["side"]=="right"]
    spacing=PARAMS["spacing"]
    world=loc._world_aligned(bone,spacing)
    canal,n=loc._find_canal(world,PARAMS["min_canal_area_mm2"])
    fr=loc._vertebra_frame(world,canal,n)
    radius=np.linalg.norm(loc._mask_world_points(world)-fr.canal_center,axis=1).max()+2
    ap_axes=np.column_stack((fr.lr,fr.ap,fr.si))
    def initial_frame(im):
        return resample_to_frame(im,fr.canal_center,ap_axes,(2*radius,)*3,spacing)
    frame=initial_frame(bone)
    labs=initial_frame(labels).array
    refs=initial_frame(right).array>0
    sign=1 if fr.lr[0]<0 else -1
    edge=fr.canal_u_edges[1 if sign==1 else 0]
    s,areas,centers,comps=loc._sweep(frame,sign,edge+sign*2,0,True,20)
    j,reason=loc._isthmus_index(s,areas,(fr.canal_s_range[0]-2,fr.canal_s_range[1]+2))
    assert reason is None
    p=centers[j]
    axis=loc._axis_from_centroids(s,centers,j,5.,fr.ap)
    initial=next(x for x in baseline if x["reason"]=="automatic_initial_before_refinement")
    np.testing.assert_allclose(p,initial["center"],rtol=0,atol=1e-8)
    np.testing.assert_allclose(axis,initial["axis"],rtol=0,atol=1e-8)
    rows=[]
    subpoints=[]
    for k in np.flatnonzero((abs(s-s[j])<=5) & np.isfinite(centers[:,0])):
        row=metadata(frame,comps[k],labs[:,k,:],refs[:,k,:],k)
        sub=comps[k]&refs[:,k,:]
        local=mean_on_plane(frame,sub,k) if sub.any() else None
        rows.append(dict(offset_mm=float(s[k]-s[j]),**row,
                         public_center_lps=None if local is None else local.tolist(),
                         center_shift_mm=None if local is None else float(np.linalg.norm(centers[k]-local))))
        subpoints.append(local)
    write_table("initial_fit_planes.csv",rows)
    fit_controls={}
    for width in (5.,2.):
        ids=[i for i,row in enumerate(rows) if abs(row["offset_mm"])<=width and subpoints[i] is not None]
        fit_controls[str(width)]=dict(n=len(ids),whole_matched_deg=loc._angle_deg(loc._fit_axis(
            np.array([rows[i]["center_lps"] for i in ids]),fr.ap),normal),
            label_only_matched_deg=loc._angle_deg(loc._fit_axis(np.array([subpoints[i] for i in ids]),fr.ap),normal),
            whole_all_deg=loc._angle_deg(loc._axis_from_centroids(s,centers,j,width,fr.ap),normal))
    modes=[("automatic",p,axis),("center_only",target,axis),("axis_only",p,normal),("both",target,normal)]
    summary,all_planes=[],[]
    fig,axs=plt.subplots(2,2,figsize=(9,8))
    for mode,origin,direction in modes:
        for width in ((30.,42.,60.) if mode=="automatic" else (30.,)):
            axes=orthonormal_frame(direction,fr.lr)
            def cut(im,interp=sitk.sitkNearestNeighbor):
                return resample_to_frame(im,origin,axes,(width,24.,width),spacing,interp)
            f=cut(bone)
            y=cut(labels).array
            truth=cut(right).array>0
            assert np.array_equal(y>0,f.array>0)
            offsets,area,c,parts=loc._sweep(f,1.,0.,0.,False,width/2)
            chosen,reason=loc._isthmus_index(offsets,area,(-8.,8.))
            med=loc._median3(area)
            slices=[]
            for k in np.flatnonzero(abs(offsets)<=8):
                if parts[k] is None:
                    continue
                item=metadata(f,parts[k],y[:,k,:],truth[:,k,:],k)
                slices.append(dict(mode=mode,fov_mm=width,offset_mm=float(offsets[k]),selected=bool(k==chosen),
                                   median_area_mm2=float(med[k]),**item))
            all_planes.extend(slices)
            intact=[x for x in slices if not x["clipped"]]
            selected=next((x for x in slices if x["selected"]),None)
            info=dict(mode=mode,fov_mm=width,initial_center_error_mm=float(np.linalg.norm(origin-target)),
                      initial_axis_error_deg=loc._angle_deg(direction,normal),search_planes=len(slices),
                      intact_planes=len(intact), intact_offsets=[x["offset_mm"] for x in intact],
                      selected=selected,exit_reason=reason)
            if selected:
                info["selected_center_error_mm"]=float(np.linalg.norm(c[chosen]-target))
                info["tied_median_min_offsets"]=[x["offset_mm"] for x in slices if x["median_area_mm2"]==med[chosen]]
                if selected["clipped"]:
                    info["exit_reason"]="isthmus_contour_truncated"
                else:
                    eligible=c.copy()
                    for k in np.flatnonzero(abs(offsets-offsets[chosen])<=5):
                        if parts[k] is None or loc._touches_edge(parts[k]):
                            eligible[k]=np.nan
                    fit=loc._axis_from_centroids(offsets,eligible,chosen,5.,fr.ap)
                    info["exit_reason"]="first_axis_refit_reached" if fit is not None else "refined_axis_fit_failed"
                    info["first_refit_error_deg"]=None if fit is None else loc._angle_deg(fit,normal)
            if width==30.:
                if mode in ("automatic","both"):
                    archived=next(x for x in (baseline if mode=="automatic" else seeded) if x["iteration"]==1 and x["reason"]=="candidate")
                    np.testing.assert_allclose(c[chosen],archived["center"],rtol=0,atol=1e-8)
                    assert selected["clipped"]==archived["clipped"]
                panel=axs.flat[[m[0] for m in modes].index(mode)]
                if selected:
                    panel.imshow(cut(ct,sitk.sitkLinear).array[:,chosen,:],origin="lower",cmap="gray",vmin=-150,vmax=850)
                    # Pad contours to draw their crossings on the sampling-frame edge.
                    for mask,col in ((parts[chosen],"cyan"),(truth[:,chosen,:],"orange")):
                        panel.contour(np.arange(-1,mask.shape[1]+1),np.arange(-1,mask.shape[0]+1),
                                      np.pad(mask.astype(float),1),levels=[.5],colors=col,linewidths=1.1)
                    panel.set_title(f"{mode} | {offsets[chosen]:+.1f} mm | "+("clipped" if selected["clipped"] else "complete"))
                else:
                    panel.set_title(mode+" | "+str(reason))
                panel.axis("off")
            summary.append(info)
    write_table("first_sweep_planes.csv",all_planes)
    endpoints=[]
    for mode,origin,direction in modes:
        events=TrialTrace()
        seed=None if mode=="automatic" else {"right":dict(center=origin,axis=direction)}
        run=loc.localize_pedicles(bone,ct,trace=events,diagnostic_initial=seed,**PARAMS)
        output=next(side for side in run.sides.values() if side.side_lps=="right")
        events=[e for e in events if e["side"]=="right"]
        first=next(e for e in events if e["iteration"]==1 and e["reason"]=="candidate")
        match=next(row for row in summary if row["mode"]==mode and row["fov_mm"]==30.)
        np.testing.assert_allclose(first["center"],match["selected"]["center_lps"],rtol=0,atol=1e-8)
        assert first["clipped"]==match["selected"]["clipped"]
        refit=next((e for e in events if e["iteration"]==1 and e["reason"]=="refit_before_damping"),None)
        if refit is not None:
            np.testing.assert_allclose(loc._angle_deg(refit["axis"],normal),match["first_refit_error_deg"],atol=1e-7)
        endpoints.append(dict(mode=mode,iterations=output.iterations,exit_reason=output.exit_reason,
                              status=output.status,first_refit=refit is not None))
    print(endpoints)
    fig.suptitle("L3 right | chosen first-round section\nCyan: whole-bone component     Orange: public right pedicle")
    fig.tight_layout()
    fig.savefig(OUT/"first_slices.png",dpi=145)
    plt.close(fig)
    report=dict(initial_fit_controls=fit_controls,initial_center_lps=p.tolist(),
                reference_center_lps=target.tolist(),initial_axis=axis.tolist(),reference_axis=normal.tolist(),
                runs=summary,production_runs=endpoints)
    (OUT/"audit.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(fit_controls))
    for x in summary:
        v=x["selected"] or {}
        print(x["mode"],x["fov_mm"],x["initial_center_error_mm"],x["initial_axis_error_deg"],x["intact_planes"],
              v.get("offset_mm"),v.get("area_mm2"),v.get("right_fraction"),v.get("right_recall"),v.get("edge_pixels"),x["exit_reason"])


if __name__=="__main__":
    main()

