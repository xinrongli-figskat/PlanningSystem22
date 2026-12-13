"""Experimental contiguous AP support selection for the initial pedicle axis."""
import numpy as np


def select_support(offsets, areas, centers, middle, scan_axis, use_trend):
    """Return accepted indices, support span and a per-plane decision trail."""
    candidates = np.flatnonzero(abs(offsets - offsets[middle]) <= 5.)
    good = np.isfinite(centers).all(axis=1) & np.isfinite(areas) & (areas > 0)
    relative = np.full(len(areas), np.nan)
    if good[middle]:
        relative[good] = areas[good] / areas[middle] - 1.
    area_ok = good & (abs(relative) <= .2 + 1e-12)
    tangential = centers - np.outer(centers @ scan_axis, scan_axis)
    core = np.flatnonzero((abs(offsets-offsets[middle]) <= 1.5) & area_ok)
    core_pairs = core[:-1][np.diff(core) == 1]
    slopes = [(tangential[i+1]-tangential[i])/(offsets[i+1]-offsets[i]) for i in core_pairs]
    seed_slope = np.median(slopes,axis=0) if slopes else None
    kept = [middle] if good[middle] else []
    def point(i,why,shift=None,error=None):
        return dict(offset_mm=float(offsets[i]-offsets[middle]),
                    area_mm2=float(areas[i]) if np.isfinite(areas[i]) else None,
                    relative_area_change=float(relative[i]) if np.isfinite(relative[i]) else None,
                    center_lps=centers[i].tolist() if good[i] else None,
                    transverse_step_mm=shift,prediction_error_mm=error,decision=why)
    records=[point(middle,"center" if good[middle] else "invalid_section")]
    for sign in (-1,1):
        trail=[]
        stopped=not good[middle]
        for i in range(middle+sign, (candidates[0]-1 if sign<0 else candidates[-1]+1), sign):
            prev=i-sign
            delta=offsets[i]-offsets[prev]
            shift=error=None
            slope=None
            if good[i] and good[prev]:
                step=tangential[i]-tangential[prev]
                shift=float(np.linalg.norm(step))
                slope=step/delta
                predicted=np.median(trail[-3:],axis=0) if trail else seed_slope
                if predicted is not None:
                    error=float(np.linalg.norm(step-delta*predicted))
            if stopped:
                why="beyond_first_rejection"
            elif not good[i]:
                why="invalid_section"
            elif not area_ok[i]:
                why="area_change"
            elif use_trend and (error is None or error>abs(delta)+1e-12):
                why="transverse_trend"
            else:
                why="accepted"
                kept.append(i)
                trail.append(slope)
            records.append(point(i,why,shift,error))
            stopped=why!="accepted"
    kept=sorted(kept)
    span=float(offsets[kept[-1]]-offsets[kept[0]]) if kept else 0.
    valid=len(kept)>=3 and kept[0]<middle<kept[-1] and span>=2.
    return kept if valid else [], dict(support_span_mm=span,supported=bool(valid),
                                      planes=sorted(records,key=lambda x:x["offset_mm"]))

