"""Vertebra-level public CT evaluation. Paths in a manifest are relative to the archive cache."""
import csv
import itertools
import json
from pathlib import Path
import numpy as np
import SimpleITK as sitk

from .coords import Volume
from .feature_pipeline import FEATURE_VERSION, prepare_anatomy
from .params import load_params, parameter_fingerprint
from .anatomy.body import same_image_geometry
from .anatomy.pedicle import inscribed_width, smoothed_mask_volume, in_plane_voxel_size
from .anatomy.frames import orthonormal_frame
from .image_io import write_mha, read_mha, read_scalar_image as read
from .public_reference import angle, reference_geometry, side_masks

SIDES = ("left","right")
MODES = ("baseline","reference_initial")


class TrialTrace(list):
    record_refit = True

    def __call__(self, record):
        self.append(record)


def dump(path, record):
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def table(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(rows)


def geometry(im):
    corners = list(itertools.product(*[(0, n-1) for n in im.GetSize()]))
    return dict(size=im.GetSize(), spacing=im.GetSpacing(), origin=im.GetOrigin(),
                direction=im.GetDirection(), lps_corner_centers=[im.TransformIndexToPhysicalPoint(p) for p in corners])


def align(label, ct, known):
    a = sitk.GetArrayViewFromImage(label)
    if not np.isfinite(a).all() or not np.all(a==np.floor(a)) or a.min()<0 or a.max()>65535:
        raise ValueError("invalid label values")
    if not a.any():
        raise ValueError("empty labels")
    if same_image_geometry(label,ct):
        return sitk.Cast(label,sitk.sitkUInt16), "identical"
    if not known:
        raise ValueError("different grids without common physical-space provenance")
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(sitk.Cast(label>0,sitk.sitkUInt8))
    bbox = stats.GetBoundingBox(1)
    for idx in itertools.product(*[(i,i+n-1) for i,n in zip(bbox[:3],bbox[3:])]):
        world = label.TransformIndexToPhysicalPoint(idx)
        q = np.array(ct.TransformPhysicalPointToContinuousIndex(world))
        if (q < -.5).any() or (q > np.array(ct.GetSize())-.5).any():
            raise ValueError("foreground bounds outside CT coverage")
    out = sitk.Resample(label,ct,sitk.Transform(),sitk.sitkNearestNeighbor,0,sitk.sitkUInt16)
    if set(np.unique(a))-set(np.unique(sitk.GetArrayViewFromImage(out))):
        raise ValueError("label lost after nearest-neighbour alignment")
    return out, "nearest_neighbor_verified_common_space"


def overlay(path, ct, ref, other=None, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = sitk.GetArrayViewFromImage(ct)
    a = sitk.GetArrayViewFromImage(ref)
    b = sitk.GetArrayViewFromImage(other) if other is not None else None
    positions = np.argwhere(a>0)
    if not len(positions):
        return
    fig, axes = plt.subplots(1,3,figsize=(12,4))
    for dim,ax in enumerate(axes):
        pos = int(np.median(positions[:,dim]))
        ax.imshow(data.take(pos,dim),cmap="gray",vmin=-150,vmax=850,origin="lower")
        for mask,color in ((a,"orange"),(b,"cyan")):
            if mask is not None:
                plane = mask.take(pos,dim)
                if plane.min() < .5 < plane.max():
                    ax.contour(plane,levels=[.5],colors=color,linewidths=.8)
        ax.axis("off")
    fig.suptitle(title+" | orange: public reference; cyan: automatic")
    fig.tight_layout()
    fig.savefig(path,dpi=150)
    plt.close(fig)


def common(case):
    return {k:case[k] for k in ("dataset","case","level")}


def row(case, side, mode):
    return dict(**common(case),side=side,mode=mode,status="not_run",reason="",iterations=0,
                seed_applied=False, center_error_mm=None, axis_error_deg=None,
                own_plane_width_error_mm=None, same_plane_width_error_mm=None)


def compare_trace(trace,refs):
    for rec in trace:
        ref = refs.get(rec["side"],{})
        if ref.get("status") == "ok":
            rec["reference_center_error_mm"] = float(np.linalg.norm(np.array(rec["center"])-ref["center"]))
            rec["reference_axis_error_deg"] = angle(rec["axis"],ref["axis"])


def run_localizer(ct,labels,case,out,offset,step):
    inputs, raw, derived = (out/d for d in ("input","public_reference","derived"))
    for d in (inputs,raw,derived):
        d.mkdir()
    bone = sitk.Cast(labels>0,sitk.sitkUInt8)
    ped, body = case["pedicle_label"], case["body_label"]
    write_mha(bone,inputs/"whole.mha")
    write_mha(sitk.Cast(labels==ped,sitk.sitkUInt8),raw/"pedicle.mha")
    refs = {}
    try:
        sides, cc = side_masks(labels,ped,body)
        # Count 6-neighbour shared faces with the presumed vertebral body for provenance.
        ar = sitk.GetArrayViewFromImage(labels)
        contacts = np.zeros(int(ar.max())+1,int)
        for dim in range(3):
            a = ar.swapaxes(0,dim)
            for a1,a2 in ((a[:-1],a[1:]),(a[1:],a[:-1])):
                contacts += np.bincount(a2[(a1==body)&(a2!=body)],minlength=len(contacts))
        cc["body_contact_faces_by_value"] = contacts.tolist()
        dump(derived/"laterality.json",cc)
        cap = sitk.BinaryDilate(sitk.Cast((labels!=0)&(labels!=ped),sitk.sitkUInt8),[1]*3)
        front = sitk.BinaryDilate(sitk.Cast(labels==body,sitk.sitkUInt8),[1]*3)
        for name,im in sides.items():
            try:
                refs[name] = reference_geometry(im,cap,offset,step,body_cap=front,
                    section_writer=lambda image: write_mha(image,derived/(name+"_section.mha")))
            except ValueError as e:
                refs[name] = dict(status="unavailable",reason=str(e))
    except ValueError as e:
        refs = {s:dict(status="unavailable",reason=str(e)) for s in SIDES}
    dump(derived/"reference.json",refs)
    overlay(out/"reference.png",ct,labels==ped,title=case["level"]+" public pedicle")
    params = load_params()
    width_cfg = params["localization"]
    smooth = smoothed_mask_volume(bone,width_cfg["width_smooth_sigma_vox"])
    for ref in refs.values():
        if ref["status"] == "ok":
            normal = np.array(ref["plane_normal"])
            axes = orthonormal_frame(normal,[1,0,0])
            w = inscribed_width(smooth,np.array(ref["center"]),axes)
            if np.isfinite(w):
                w += width_cfg["width_bias_vox"]*in_plane_voxel_size(bone.GetSpacing(),bone.GetDirection(),normal)
                ref["production_width_at_reference_plane_mm"] = float(w)
    dump(derived/"reference.json",refs)
    v = Volume.from_sitk(ct)
    rows = []
    for mode in MODES:
        trace = TrialTrace()
        seeds = {s:refs[s] for s in SIDES if refs[s]["status"]=="ok"}
        try:
            anatomy = prepare_anatomy(v,bone,params=params,trace=trace,
                                      diagnostic_initial=seeds if mode=="reference_initial" else None)
            compare_trace(trace,refs)
            found = {s.side_lps:s for s in anatomy.pedicles.sides.values()}
            for name in SIDES:
                r = row(case,name,mode)
                side = found.get(name)
                ref = refs[name]
                r.update(reference_status=ref["status"], reference_reason=ref.get("reason"),
                         offset_status=ref.get("offset_status"), reference_width_mm=ref.get("width_mm"))
                r["seed_applied"] = any(t["side"]==name and t["reason"]=="reference_initial_before_refinement" for t in trace)
                supported = [t for t in trace if t["side"]==name and "reference_center_error_mm" in t]
                if supported:
                    last = supported[-1]
                    r.update(last_trace_reason=last["reason"],last_trace_center_error_mm=last["reference_center_error_mm"],
                             last_trace_axis_error_deg=last["reference_axis_error_deg"])
                r["same_plane_probe_status"] = ("measured" if "production_width_at_reference_plane_mm" in ref
                                               else "width_unavailable_or_no_reference")
                if mode=="reference_initial" and name not in seeds:
                    r["reason"]="reference_unavailable"
                elif side is None:
                    r.update(status="failed",reason=anatomy.pedicles.status)
                else:
                    r.update(status=side.status,reason=side.exit_reason,iterations=side.iterations,
                             residual_deg=side.last_angle_change_deg)
                    if ref.get("production_width_at_reference_plane_mm") is not None:
                        r["same_plane_width_error_mm"]=abs(ref["production_width_at_reference_plane_mm"]-ref["width_mm"])
                    if side.status=="ok":
                        r.update(center_lps_mm=side.isthmus_center.tolist(),axis_lps=side.axis.tolist(),
                                 width_mm=side.width_inscribed_outer)
                        if ref["status"]=="ok":
                            r.update(center_error_mm=float(np.linalg.norm(side.isthmus_center-ref["center"])),
                                     axis_error_deg=angle(side.axis,ref["axis"]),
                                     own_plane_width_error_mm=abs(side.width_inscribed_outer-ref["width_mm"]))
                rows.append(r)
        except Exception as e:
            recorded = {r["side"] for r in rows if r["mode"]==mode}
            rows.extend(dict(row(case,s,mode),reason=str(e),status="execution_error")
                        for s in SIDES if s not in recorded)
        dump(out/(mode+"_trace.json"),trace)
    return rows


def f4_row(case):
    return dict(**common(case),auto_status="blocked",reason="",reference_hu=None,
                reference_voxels=None,reference_mm3=None,auto_hu=None,auto_voxels=None,
                auto_mm3=None,abs_hu_difference=None,relative_difference=None,dice=None)


def run_f4(ct,labels,case,out,cache):
    r = f4_row(case)
    public = sitk.Cast(labels==case["cancellous_label"],sitk.sitkUInt8)
    mask = sitk.GetArrayViewFromImage(public)>0
    count = int(mask.sum())
    if count==0:
        raise ValueError("empty selected cancellous label")
    voxel = float(np.prod(ct.GetSpacing()))
    r.update(reference_hu=float(sitk.GetArrayViewFromImage(ct)[mask].mean(dtype=np.float64)),
             reference_voxels=count,reference_mm3=count*voxel)
    write_mha(public,out/"public_cancellous.mha")
    restored = read_mha(out/"public_cancellous.mha")
    if not same_image_geometry(restored,ct) or not np.array_equal(sitk.GetArrayViewFromImage(restored),mask):
        raise ValueError("public ROI readback mismatch")
    overlay(out/"f4.png",ct,public,title=case["level"]+" reference")
    try:
        pred = read(cache/case["whole"])
        use = sitk.Cast(pred==case["whole_label"],sitk.sitkUInt8)
        bone,r["bone_alignment"] = align(use,ct,case.get("whole_same_space",False))
        r["bone_source"]=case["whole_source"]
        write_mha(bone,out/"independent_whole.mha")
        r["reference_inside_independent_whole_fraction"]=float((sitk.GetArrayViewFromImage(bone)[mask]>0).mean())
        overlay(out/"independent_whole.png",ct,public,bone,title=case["level"]+" independent whole vertebra")
        st = sitk.LabelShapeStatisticsImageFilter()
        st.Execute(bone)
        bb = st.GetBoundingBox(1)
        lo = np.maximum(0,np.array(bb[:3])-16)
        hi = np.minimum(ct.GetSize(),np.array(bb[:3])+bb[3:]+16)
        def crop(im):
            return sitk.RegionOfInterest(im,(hi-lo).tolist(),lo.tolist())
        # Crop from the independent whole mask only. Final evaluation is on full CT.
        anatomy=prepare_anatomy(Volume.from_sitk(crop(ct)),crop(bone))
        roi=anatomy.body_region
        auto=sitk.Image(ct.GetSize(),sitk.sitkUInt8)
        auto.CopyInformation(ct)
        auto=sitk.Paste(auto,roi.mask,roi.mask.GetSize(),[0,0,0],lo.tolist())
        write_mha(auto,out/"automatic_f4.mha")
        b=sitk.GetArrayViewFromImage(auto)>0
        n=int(b.sum())
        r.update(auto_voxels=n,auto_mm3=n*voxel,junction_status=roi.junction_status,
                 cortical_margin_mm=roi.cortical_margin_mm,flags=roi.flags,
                 dice=2*int((b&mask).sum())/(n+count))
        if n:
            hu=float(anatomy.body_features["f4_body_hu"])
            if not np.isclose(hu,sitk.GetArrayViewFromImage(ct)[b].mean(dtype=np.float64),atol=1e-4):
                raise ValueError("automatic HU readback mismatch")
            diff=abs(hu-r["reference_hu"])
            r.update(auto_status="produced",auto_hu=hu,abs_hu_difference=diff,
                     relative_difference=diff/abs(r["reference_hu"]) if r["reference_hu"] else None)
        else:
            r.update(auto_status="empty",reason=",".join(roi.flags))
        overlay(out/"f4.png",ct,public,auto,title=case["level"]+" F4 | "+r["auto_status"])
    except (OSError,ValueError,RuntimeError,KeyError) as e:
        r.update(reason=str(e))
    return r


def run(manifest,cache,output,offset,step):
    config=json.loads(manifest.read_text(encoding="utf-8-sig"))
    output.mkdir(parents=True,exist_ok=False)
    dump(output/"manifest.json",config)
    sides, f4 = [], []
    for case in config["cases"]:
        out=output/(case["dataset"]+"_"+case["case"]+"_"+case["level"])
        out.mkdir()
        print("Running",out.name,flush=True)
        try:
            ct=read(cache/case["ct"])
            if not np.isfinite(sitk.GetArrayViewFromImage(ct)).all():
                raise ValueError("nonfinite CT values")
            original=read(cache/case["labels"])
            labels,action=align(original,ct,case.get("known_common_space",False))
            label_array=sitk.GetArrayViewFromImage(labels)
            touches=[[int(np.count_nonzero(np.take(label_array,i,axis=ax))) for i in (0,-1)] for ax in (2,1,0)]
            dump(out/"geometry.json",dict(ct=geometry(ct),labels=geometry(original),alignment=action,
                                         foreground_on_xyz_crop_faces=touches,
                                         ct_value_range=[float(np.min(sitk.GetArrayViewFromImage(ct))),float(np.max(sitk.GetArrayViewFromImage(ct)))],
                                         label_values=np.unique(sitk.GetArrayViewFromImage(labels)).tolist(),
                                         feature_version=FEATURE_VERSION,params_hash=parameter_fingerprint(load_params())))
            if case["dataset"]=="LumASe":
                sides.extend(run_localizer(ct,labels,case,out,offset,step))
            else:
                f4.append(run_f4(ct,labels,case,out,cache))
        except Exception as e:
            import traceback
            (out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8")
            if case["dataset"]=="LumASe":
                sides.extend(dict(row(case,s,m),reason=str(e),status="input_or_reference_error")
                             for m in MODES for s in SIDES)
            else:
                f4.append(dict(f4_row(case),reason=str(e)))
        dump(output/"sides.json",sides)
        dump(output/"f4.json",f4)
        table(output/"sides.csv",sides)
        table(output/"f4.csv",f4)
    return sides,f4

