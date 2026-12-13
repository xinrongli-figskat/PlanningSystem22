"""Independent reference geometry derived solely from a public anatomical label."""
import numpy as np
import SimpleITK as sitk
from .coords import Volume


def components(im):
    cc = sitk.RelabelComponent(sitk.ConnectedComponent(sitk.Cast(im, sitk.sitkUInt8), True))
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(cc)
    return cc, stats


def side_masks(labels, pedicle, body):
    cc, st = components(labels == pedicle)
    vb = sitk.LabelShapeStatisticsImageFilter()
    vb.Execute(sitk.Cast(labels == body, sitk.sitkUInt8))
    if not vb.HasLabel(1) or len(st.GetLabels()) < 2:
        raise ValueError("missing body or two separate pedicle components")
    mid = vb.GetCentroid(1)[0]
    sizes = [st.GetNumberOfPixels(k) for k in st.GetLabels()]
    if len(sizes) > 2 and sizes[2] > 0.05 * sizes[1]:
        raise ValueError("ambiguous fragmented pedicle components")
    out = {}
    for k in (1, 2):
        im = sitk.Cast(cc == k, sitk.sitkUInt8)
        v = Volume.from_sitk(im)
        pts = v.geom.index_to_world(np.argwhere(v.array)[:, ::-1])
        side = "left" if pts[:, 0].mean() > mid else "right"
        if side in out or (pts[:, 0].min() <= mid <= pts[:, 0].max()):
            raise ValueError("component crosses body midplane or side conflict")
        out[side] = im
    return out, dict(midplane_lps_x_mm=mid, component_voxels=sizes)


def anterior_axis(points):
    """Median pairwise slopes of AP-binned centroids, insensitive to label-end outliers."""
    y = points[:, 1]
    centers = []
    for lo in np.arange(np.percentile(y, 8), np.percentile(y, 92), 1.0):
        section = points[(y >= lo) & (y < lo + 1)]
        if len(section) >= 4:
            centers.append(section.mean(axis=0))
    slopes = [(b-a)/(b[1]-a[1]) for i,a in enumerate(centers) for b in centers[i+1:]
              if b[1]-a[1] >= 2.]
    if not slopes:
        raise ValueError("insufficient AP extent for local centreline")
    d = -np.median(slopes, axis=0)
    return d / np.linalg.norm(d)


def angle(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.degrees(np.arccos(np.clip(abs(a@b)/(np.linalg.norm(a)*np.linalg.norm(b)), 0, 1))))


def sample_grid(axis, half, pitch):
    u = np.cross(axis, [0., 0., 1.])
    if np.linalg.norm(u) < 1e-5:
        raise ValueError("axis has no reliable AP direction")
    u /= np.linalg.norm(u)
    w = np.cross(axis, u)
    x = np.arange(-half, half+pitch/2, pitch)
    xx, yy = np.meshgrid(x, x)
    return xx[:, :, None]*u + yy[:, :, None]*w


def reference_geometry(im, cap_img=None, offset=2., step=.5, pitch=.25, body_cap=None,
                       section_writer=None):
    """Contour the binary occupancy at 0.5 on an oblique plane in physical space."""
    if min(offset, step, pitch) <= 0:
        raise ValueError("positive distances required")
    vol = Volume.from_sitk(im)
    indices = np.argwhere(vol.array)[:, ::-1]
    if not len(indices) or np.any(indices.min(axis=0) == 0) or np.any(indices.max(axis=0) == vol.geom.size-1):
        raise ValueError("component missing or cut by source image")
    pts = vol.geom.index_to_world(indices)
    axis = anterior_axis(pts)
    if body_cap is not None and cap_img is not None:
        # The two annotated attachment surfaces orient short, oblique bridges.
        attached = sitk.GetArrayViewFromImage(cap_img) > 0
        front_surface = sitk.GetArrayViewFromImage(body_cap) > 0
        faces = [vol.geom.index_to_world(np.argwhere((vol.array > 0) & m)[:, ::-1])
                 for m in (attached & ~front_surface, front_surface)]
        if min(map(len,faces)) >= 3:
            line = faces[1].mean(axis=0)-faces[0].mean(axis=0)
            if line[1] >= -1.:
                raise ValueError("anterior/posterior interfaces inconsistent")
            axis = line/np.linalg.norm(line)
    origin = np.median(pts, axis=0)
    projection = (pts-origin)@axis
    # Bound the usable segment by the central distribution, not a few extreme voxels.
    lo, hi = np.percentile(projection, [5,95])
    steps = np.arange(np.ceil(lo/step), np.floor(hi/step)+1)*step
    grid = sample_grid(axis, 19., pitch)
    caps = Volume.from_sitk(cap_img) if cap_img is not None else None

    def section(t):
        plane = origin + t*axis + grid
        comp = vol.sample_linear(plane.reshape(-1,3), fill=0).reshape(grid.shape[:2]) >= 0.5
        if not comp.any() or np.any(comp[[0,-1]]) or np.any(comp[:,[0,-1]]):
            return None
        xyz = plane[comp]
        # Interfaces with adjacent annotated substructures reveal obliquely cut ends.
        if caps is not None and caps.sample_nearest(xyz, fill=0).mean() > .08:
            return None
        ids, stats = components(sitk.GetImageFromArray(comp.astype('uint8')))
        if len(stats.GetLabels()) > 1:
            if stats.GetNumberOfPixels(2) > .05*stats.GetNumberOfPixels(1):
                return None
            comp = sitk.GetArrayFromImage(ids) == 1
            xyz = plane[comp]
        return comp, xyz.mean(axis=0), len(xyz)*pitch*pitch, plane

    sections = [section(t) for t in steps]
    eligible = []
    for i, row in enumerate(sections):
        if row is None or steps[i]-step < lo+step or steps[i]+step > hi-step:
            continue
        if any(s is None for t,s in zip(steps,sections) if abs(t-steps[i]) <= step+1e-8):
            continue
        eligible.append(i)
    if not eligible:
        raise ValueError("no complete internal plane with adjacent section support")
    i = min(eligible, key=lambda j: (sections[j][2], abs(steps[j])))
    mask, center, area, plane = sections[i]
    back = section(steps[i]-offset) if steps[i]-offset >= lo+step else None
    front = section(steps[i]+offset) if steps[i]+offset <= hi-step else None
    if back is not None and front is not None:
        local = front[1]-back[1]
        fit_points = [back[1],center,front[1]]
    else:
        # Preserve a missing requested offset. Fit three observed interior
        # section centroids at the widest supported symmetric spacing instead.
        radius_steps = 1
        for k in range(2,int(np.floor(offset/step))+1):
            if i-k<0 or i+k>=len(sections) or sections[i-k] is None or sections[i+k] is None:
                break
            radius_steps=k
        fit_points=[sections[i-radius_steps][1],center,sections[i+radius_steps][1]]
        xyz=np.asarray(fit_points)
        local=np.linalg.svd(xyz-xyz.mean(axis=0),full_matrices=False)[2][0]
        if local @ (xyz[-1]-xyz[0]) < 0:
            local=-local
    local /= np.linalg.norm(local)
    if local[1] >= 0:
        raise ValueError("local direction conflicts with patient anterior")
    # Each exposed pixel edge is a segment, not a point. Optimise the circle
    # centre below the sampling pitch without smoothing away the digital rim.
    edges = []
    tangents = []
    for ax in (0,1):
        m = mask.swapaxes(0,ax)
        coord = plane.swapaxes(0,ax)
        cross = m[1:] != m[:-1]
        edge_midpoints = (coord[1:][cross]+coord[:-1][cross])/2
        edges.extend(edge_midpoints.tolist())
        tangent = (coord[0,1]-coord[0,0])/pitch
        tangents.extend([tangent]*len(edge_midpoints))
    edges_arr = np.array(edges)
    tangents = np.array(tangents)
    def clearance(points):
        delta = points[:,None,:] - edges_arr
        along = np.clip(np.einsum("ijk,jk->ij",delta,tangents),-pitch/2,pitch/2)
        residual = delta-along[:,:,None]*tangents
        return np.sqrt(np.einsum("ijk,ijk->ij",residual,residual).min(axis=1))
    coords = plane[mask]
    dist = np.concatenate([clearance(q) for q in np.array_split(coords,1+len(coords)//128)])
    start = coords[np.argmax(dist)]
    radius = float(dist.max())
    for scale in (pitch/4,pitch/16):
        u = plane[0,1]-plane[0,0]
        w = plane[1,0]-plane[0,0]
        options = [start+(i*u+j*w)*scale/pitch for i in range(-3,4) for j in range(-3,4)]
        if radius > 3*np.sqrt(2)*scale:
            distances = clearance(np.array(options))
            start = options[int(distances.argmax())]
            radius = float(distances.max())
    if section_writer is not None:
        section_image=sitk.GetImageFromArray(mask[None,:,:].astype(np.uint8))
        u,w=(plane[0,1]-plane[0,0])/pitch,(plane[1,0]-plane[0,0])/pitch
        section_image.SetOrigin(tuple(plane[0,0]))
        section_image.SetSpacing((pitch,pitch,step))
        section_image.SetDirection(tuple(np.column_stack((u,w,axis)).ravel()))
        section_writer(section_image)
    return dict(source="derived_from_public_segmentation", status="ok", center=center.tolist(),
                axis=local.tolist(), plane_normal=axis.tolist(), posterior=back[1].tolist() if back else None,
                anterior=front[1].tolist() if front else None, plane_offset_mm=offset, scan_step_mm=step, pixel_mm=pitch,
                axis_source="offset_pair" if back and front else "three_interior_centroids",
                axis_fit_points_lps_mm=np.asarray(fit_points).tolist(),
                offset_status="ok" if back and front else "offset_outside_valid_segment",
                posterior_distance_mm=float(np.linalg.norm(center-back[1])) if back else None,
                anterior_distance_mm=float(np.linalg.norm(center-front[1])) if front else None,
                area_mm2=area, width_mm=float(2*radius), contour_lps_mm=edges,
                profile=[[float(t),None if s is None else s[2]] for t,s in zip(steps,sections)],
                eligible_offsets_mm=steps[eligible].tolist(), chosen_offset_mm=float(steps[i]),
                circle_center=start.tolist(),
                center_definition="area centroid; 0.5 trilinear occupancy on oblique grid; subpixel maximum disk against exposed pixel edge segments")

