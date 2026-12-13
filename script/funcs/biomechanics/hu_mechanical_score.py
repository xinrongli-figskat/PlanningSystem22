"""基于 CT-HU 骨密度加权的螺钉力学稳定性评分。

本模块只提供独立算法函数，不接入界面，也不修改现有 AI 预测流程。
兼容旧版 PyVista，距离计算使用 VTK locator/implicit distance，避免依赖
``mesh.distance()``、``mesh.sample_points()`` 等新版本 API。
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import vtk

try:
    from funcs.biomechanics.pullout_force_estimator import estimate_pullout_force
except Exception:
    try:
        from .pullout_force_estimator import estimate_pullout_force
    except Exception:
        estimate_pullout_force = None

try:
    from funcs.biomechanics.long_term_stability import estimate_long_term_stability
except Exception:
    try:
        from .long_term_stability import estimate_long_term_stability
    except Exception:
        estimate_long_term_stability = None

try:
    import SimpleITK as sitk
except Exception:  # pragma: no cover - 运行环境缺少 SimpleITK 时由主函数返回错误结果
    sitk = None


# 为了避免在大 CT 上一次遍历过多体素，这里只在螺钉包围盒附近采样，并设置内部上限。
MAX_CONTACT_SAMPLE_VOXELS = 200000
MAX_DISTANCE_SAMPLE_POINTS = 5000


def _empty_result(reason: str = "") -> Dict[str, object]:
    """返回统一的空结果，便于上层 UI 或调用方直接读取字段。"""
    return {
        "mechanical_score": 0.0,
        "hu_weighted_contact_score": 0.0,
        "cortical_support_ratio": 0.0,
        "safety_distance_score": 0.0,
        "mean_contact_hu": 0.0,
        "max_contact_hu": 0.0,
        "min_contact_hu": 0.0,
        "contact_voxel_count": 0,
        "cortical_voxel_count": 0,
        "min_distance_to_bone_surface": 0.0,
        "risk_level": "high",
        "screw_total_length_mm": 0.0,
        "embedded_length_mm": 0.0,
        "embedded_length_ratio": 0.0,
        "embedded_mean_hu": 0.0,
        "pullout_resistance_score": 0.0,
        "pullout_risk_level": "high",
        "reason": reason,
    }


def _is_valid_polydata(mesh) -> bool:
    """检查 PyVista/VTK PolyData 是否可用于距离和包围盒计算。"""
    return (
        mesh is not None
        and hasattr(mesh, "GetNumberOfPoints")
        and mesh.GetNumberOfPoints() > 0
        and hasattr(mesh, "GetBounds")
    )


def _clip01(value: float) -> float:
    """将分数限制在 0 到 1 之间。"""
    return float(np.clip(value, 0.0, 1.0))


def _get_image_metadata(sitk_image) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[int, int, int]]:
    """读取 SimpleITK 图像的 origin、spacing、direction 和 size。"""
    origin = np.asarray(sitk_image.GetOrigin(), dtype=float)
    spacing = np.asarray(sitk_image.GetSpacing(), dtype=float)
    direction = np.asarray(sitk_image.GetDirection(), dtype=float).reshape(3, 3)
    size = tuple(int(v) for v in sitk_image.GetSize())
    return origin, spacing, direction, size


def _world_to_continuous_index(
    points: np.ndarray,
    origin: np.ndarray,
    spacing: np.ndarray,
    direction: np.ndarray,
) -> np.ndarray:
    """将物理坐标转换为连续体素索引，兼容带方向矩阵的 CT。"""
    local = np.linalg.solve(direction, (points - origin).T).T
    return local / spacing


def _indices_to_world_points(
    indices_xyz: np.ndarray,
    origin: np.ndarray,
    spacing: np.ndarray,
    direction: np.ndarray,
) -> np.ndarray:
    """将 x/y/z 体素索引转换为物理坐标点。"""
    scaled = indices_xyz.astype(float) * spacing
    return origin + scaled.dot(direction.T)


def _get_screw_voxel_bounds(
    screw_model,
    origin: np.ndarray,
    spacing: np.ndarray,
    direction: np.ndarray,
    image_size: Tuple[int, int, int],
    margin_mm: float,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """根据螺钉包围盒计算需要采样的 CT 体素范围。"""
    bounds = screw_model.GetBounds()
    if bounds is None or len(bounds) != 6:
        return None

    # 螺钉物理包围盒 8 个角点，向外扩展接触距离。
    x0, x1, y0, y1, z0, z1 = [float(v) for v in bounds]
    corners = np.array(
        [
            [x0 - margin_mm, y0 - margin_mm, z0 - margin_mm],
            [x0 - margin_mm, y0 - margin_mm, z1 + margin_mm],
            [x0 - margin_mm, y1 + margin_mm, z0 - margin_mm],
            [x0 - margin_mm, y1 + margin_mm, z1 + margin_mm],
            [x1 + margin_mm, y0 - margin_mm, z0 - margin_mm],
            [x1 + margin_mm, y0 - margin_mm, z1 + margin_mm],
            [x1 + margin_mm, y1 + margin_mm, z0 - margin_mm],
            [x1 + margin_mm, y1 + margin_mm, z1 + margin_mm],
        ],
        dtype=float,
    )

    continuous = _world_to_continuous_index(corners, origin, spacing, direction)
    min_idx = np.floor(np.min(continuous, axis=0)).astype(int)
    max_idx = np.ceil(np.max(continuous, axis=0)).astype(int)

    image_max = np.asarray(image_size, dtype=int) - 1
    min_idx = np.maximum(min_idx, 0)
    max_idx = np.minimum(max_idx, image_max)

    if np.any(max_idx < min_idx):
        return None
    return min_idx, max_idx


def _iter_sample_indices(min_idx: np.ndarray, max_idx: np.ndarray) -> np.ndarray:
    """在包围盒体素范围内生成采样索引，必要时自动加大步长控制数量。"""
    counts = max_idx - min_idx + 1
    total = int(np.prod(counts))
    stride = 1
    if total > MAX_CONTACT_SAMPLE_VOXELS:
        stride = int(math.ceil((float(total) / float(MAX_CONTACT_SAMPLE_VOXELS)) ** (1.0 / 3.0)))
        stride = max(stride, 1)

    xs = np.arange(min_idx[0], max_idx[0] + 1, stride, dtype=int)
    ys = np.arange(min_idx[1], max_idx[1] + 1, stride, dtype=int)
    zs = np.arange(min_idx[2], max_idx[2] + 1, stride, dtype=int)
    grid = np.meshgrid(xs, ys, zs, indexing="ij")
    return np.column_stack([axis.ravel() for axis in grid])


def _build_implicit_distance(polydata):
    """创建 VTK 隐式距离对象，用于点到模型表面的兼容距离计算。"""
    distance = vtk.vtkImplicitPolyDataDistance()
    distance.SetInput(polydata)
    return distance


def _evaluate_abs_distance(distance_filter, points: np.ndarray) -> np.ndarray:
    """批量计算点到 PolyData 表面的绝对距离。"""
    values = np.empty(points.shape[0], dtype=float)
    for i, point in enumerate(points):
        values[i] = abs(float(distance_filter.EvaluateFunction(point.tolist())))
    return values


def _sample_contact_hu_values(
    sitk_image,
    screw_model,
    contact_distance_mm: float,
) -> np.ndarray:
    """采样螺钉表面附近体素的 HU 值。"""
    if sitk is None:
        return np.asarray([], dtype=float)

    origin, spacing, direction, image_size = _get_image_metadata(sitk_image)
    bounds = _get_screw_voxel_bounds(
        screw_model,
        origin,
        spacing,
        direction,
        image_size,
        max(contact_distance_mm, 0.0),
    )
    if bounds is None:
        return np.asarray([], dtype=float)

    min_idx, max_idx = bounds
    indices_xyz = _iter_sample_indices(min_idx, max_idx)
    if indices_xyz.size == 0:
        return np.asarray([], dtype=float)

    world_points = _indices_to_world_points(indices_xyz, origin, spacing, direction)
    screw_distance = _build_implicit_distance(screw_model)
    distances = _evaluate_abs_distance(screw_distance, world_points)
    contact_mask = distances <= float(contact_distance_mm)
    if not np.any(contact_mask):
        return np.asarray([], dtype=float)

    contact_indices = indices_xyz[contact_mask]
    image_array = sitk.GetArrayFromImage(sitk_image)

    # SimpleITK 转出的数组顺序为 z/y/x，而体素索引为 x/y/z。
    hu_values = image_array[
        contact_indices[:, 2],
        contact_indices[:, 1],
        contact_indices[:, 0],
    ]
    return np.asarray(hu_values, dtype=float)


def _sample_screw_points(points: np.ndarray) -> np.ndarray:
    """对螺钉点做等距抽样，避免距离检测在超密模型上过慢。"""
    if points.shape[0] <= MAX_DISTANCE_SAMPLE_POINTS:
        return points

    indices = np.linspace(0, points.shape[0] - 1, MAX_DISTANCE_SAMPLE_POINTS).astype(int)
    return points[indices]


def _count_outside_bone_points(bone_model, sample_points: np.ndarray) -> int:
    """使用 VTK 判断螺钉采样点中有多少位于骨模型外。"""
    vtk_points = vtk.vtkPoints()
    vtk_points.SetNumberOfPoints(sample_points.shape[0])
    for i, point in enumerate(sample_points):
        vtk_points.SetPoint(i, float(point[0]), float(point[1]), float(point[2]))

    point_polydata = vtk.vtkPolyData()
    point_polydata.SetPoints(vtk_points)

    selector = vtk.vtkSelectEnclosedPoints()
    selector.SetInputData(point_polydata)
    selector.SetSurfaceData(bone_model)
    selector.SetTolerance(0.001)
    selector.Update()

    outside_count = 0
    for i in range(sample_points.shape[0]):
        if selector.IsInside(i) == 0:
            outside_count += 1
    return outside_count


def _compute_safety_distance_score(
    bone_model,
    screw_model,
    safe_distance_mm: float,
) -> Tuple[float, float, int]:
    """计算螺钉点到骨表面的最小距离、安全分数和骨外点数量。"""
    if not hasattr(screw_model, "points"):
        return 0.0, 0.0, 0

    screw_points = np.asarray(screw_model.points, dtype=float)
    if screw_points.size == 0:
        return 0.0, 0.0, 0

    sample_points = _sample_screw_points(screw_points)
    bone_distance = _build_implicit_distance(bone_model)
    distances = _evaluate_abs_distance(bone_distance, sample_points)

    min_distance = float(np.min(distances)) if distances.size > 0 else 0.0
    denom = max(float(safe_distance_mm), 1e-6)
    safety_score = _clip01(min_distance / denom)

    outside_count = _count_outside_bone_points(bone_model, sample_points)
    if outside_count > 0:
        outside_ratio = float(outside_count) / float(sample_points.shape[0])
        safety_score = _clip01(safety_score * (1.0 - outside_ratio))

    return safety_score, min_distance, outside_count


def _risk_level(mechanical_score: float) -> str:
    """根据综合评分给出风险等级。"""
    if mechanical_score >= 0.75:
        return "low"
    if mechanical_score >= 0.45:
        return "medium"
    return "high"


def _estimate_screw_axis_and_length(screw_model) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
    """使用 PCA 估计螺钉主轴、中心点、总长度和投影范围。"""
    if not hasattr(screw_model, "points"):
        raise ValueError("screw_model has no points")

    points = np.asarray(screw_model.points, dtype=float)
    if points.ndim != 2 or points.shape[0] < 2 or points.shape[1] != 3:
        raise ValueError("screw_model points are invalid")

    center = np.mean(points, axis=0)
    centered = points - center
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    axis = vh[0]
    axis_norm = np.linalg.norm(axis)
    if axis_norm <= 1e-8:
        raise ValueError("cannot estimate screw axis")
    axis = axis / axis_norm

    projections = centered.dot(axis)
    min_projection = float(np.min(projections))
    max_projection = float(np.max(projections))
    total_length = max_projection - min_projection
    if total_length <= 1e-8:
        raise ValueError("screw length is too small")

    return axis, center, float(total_length), min_projection, max_projection


def _sample_points_along_axis(
    axis: np.ndarray,
    center: np.ndarray,
    min_projection: float,
    max_projection: float,
    sample_count: int = 100,
) -> Tuple[np.ndarray, np.ndarray]:
    """沿螺钉主轴均匀生成采样点。"""
    sample_count = max(int(sample_count), 2)
    projections = np.linspace(min_projection, max_projection, sample_count)
    points = center + np.outer(projections, axis)
    return points, projections


def _classify_points_inside_bone(bone_model, points: np.ndarray) -> Optional[np.ndarray]:
    """使用 VTK 判断采样点是否位于骨模型内部。"""
    if points.size == 0:
        return np.asarray([], dtype=bool)

    try:
        vtk_points = vtk.vtkPoints()
        vtk_points.SetNumberOfPoints(points.shape[0])
        for i, point in enumerate(points):
            vtk_points.SetPoint(i, float(point[0]), float(point[1]), float(point[2]))

        point_polydata = vtk.vtkPolyData()
        point_polydata.SetPoints(vtk_points)

        selector = vtk.vtkSelectEnclosedPoints()
        selector.SetInputData(point_polydata)
        selector.SetSurfaceData(bone_model)
        selector.SetTolerance(0.001)
        selector.Update()

        inside = np.zeros(points.shape[0], dtype=bool)
        for i in range(points.shape[0]):
            inside[i] = selector.IsInside(i) == 1
        return inside
    except Exception as exc:
        print("[PULLOUT WARNING] failed to classify inside bone:", exc)
        return None


def _sample_hu_at_world_points(sitk_image, points: np.ndarray) -> np.ndarray:
    """从 SimpleITK 图像中提取物理坐标点对应的 HU 值。"""
    if sitk is None or sitk_image is None or points.size == 0:
        return np.asarray([], dtype=float)

    origin, spacing, direction, image_size = _get_image_metadata(sitk_image)
    continuous = _world_to_continuous_index(points, origin, spacing, direction)
    indices = np.rint(continuous).astype(int)
    image_size_array = np.asarray(image_size, dtype=int)
    valid = np.all((indices >= 0) & (indices < image_size_array), axis=1)
    if not np.any(valid):
        return np.asarray([], dtype=float)

    valid_indices = indices[valid]
    image_array = sitk.GetArrayFromImage(sitk_image)
    hu_values = image_array[
        valid_indices[:, 2],
        valid_indices[:, 1],
        valid_indices[:, 0],
    ]
    return np.asarray(hu_values, dtype=float)


def _compute_embedded_length(total_length: float, inside_mask: np.ndarray) -> Tuple[float, float]:
    """根据轴向采样点的骨内比例估计骨内包埋长度。"""
    if total_length <= 0.0 or inside_mask.size < 2:
        return 0.0, 0.0

    inside_float = inside_mask.astype(float)
    segment_fraction = (inside_float[:-1] + inside_float[1:]) * 0.5
    segment_length = float(total_length) / float(inside_mask.size - 1)
    embedded_length = float(np.sum(segment_fraction) * segment_length)
    embedded_ratio = _clip01(embedded_length / max(float(total_length), 1e-6))
    return embedded_length, embedded_ratio


def _pullout_risk_level(pullout_resistance_score: float) -> str:
    """根据抗拔出稳定性评分给出抗拔出风险等级。"""
    if pullout_resistance_score >= 0.75:
        return "low"
    if pullout_resistance_score >= 0.45:
        return "medium"
    return "high"


def _compute_pullout_metrics(
    sitk_image,
    bone_model,
    screw_model,
    hu_min: float,
    hu_max: float,
    cortical_support_ratio: float,
) -> Dict[str, object]:
    """计算骨内包埋长度和 HU 加权抗拔出稳定性评分。"""
    metrics = {
        "screw_total_length_mm": 0.0,
        "embedded_length_mm": 0.0,
        "embedded_length_ratio": 0.0,
        "embedded_mean_hu": 0.0,
        "pullout_resistance_score": 0.0,
        "pullout_risk_level": "high",
    }

    try:
        axis, center, total_length, min_projection, max_projection = _estimate_screw_axis_and_length(screw_model)
        sample_points, _ = _sample_points_along_axis(
            axis,
            center,
            min_projection,
            max_projection,
            sample_count=100,
        )
        inside_mask = _classify_points_inside_bone(bone_model, sample_points)
        if inside_mask is None:
            print("[PULLOUT WARNING] inside-bone classification unavailable, using zero embedded length")
            metrics["screw_total_length_mm"] = float(total_length)
            return metrics

        embedded_length, embedded_ratio = _compute_embedded_length(total_length, inside_mask)
        embedded_points = sample_points[inside_mask]
        embedded_hu_values = _sample_hu_at_world_points(sitk_image, embedded_points)
        embedded_mean_hu = float(np.mean(embedded_hu_values)) if embedded_hu_values.size > 0 else 0.0
        normalized_embedded_hu = _clip01((embedded_mean_hu - float(hu_min)) / (float(hu_max) - float(hu_min)))
        pullout_resistance_score = (
            0.4 * embedded_ratio
            + 0.4 * normalized_embedded_hu
            + 0.2 * _clip01(cortical_support_ratio)
        )
        pullout_resistance_score = _clip01(pullout_resistance_score)

        metrics.update({
            "screw_total_length_mm": float(total_length),
            "embedded_length_mm": float(embedded_length),
            "embedded_length_ratio": float(embedded_ratio),
            "embedded_mean_hu": float(embedded_mean_hu),
            "pullout_resistance_score": float(pullout_resistance_score),
            "pullout_risk_level": _pullout_risk_level(pullout_resistance_score),
        })
    except Exception as exc:
        print("[PULLOUT WARNING] failed to compute pullout metrics:", exc)

    return metrics


def evaluate_screw_mechanical_stability(
    sitk_image,
    bone_model,
    screw_model,
    hu_min=-200,
    hu_max=2000,
    cortical_hu_threshold=800,
    contact_distance_mm=1.5,
    safe_distance_mm=1.0,
) -> dict:
    """评估基于 CT-HU 骨密度加权的螺钉力学稳定性。

    参数:
        sitk_image: SimpleITK.Image 类型 CT 图像。
        bone_model: PyVista/VTK PolyData 类型骨骼模型。
        screw_model: PyVista/VTK PolyData 类型螺钉模型。
        hu_min: HU 归一化下限。
        hu_max: HU 归一化上限。
        cortical_hu_threshold: 皮质骨 HU 阈值。
        contact_distance_mm: 螺钉表面附近的接触体素距离阈值。
        safe_distance_mm: 安全距离归一化阈值。

    返回:
        包含综合分数、HU 接触强度、皮质骨支撑比例、安全距离分数和风险等级的字典。
    """
    if sitk_image is None:
        return _empty_result("sitk_image is None")
    if sitk is None:
        return _empty_result("SimpleITK is not available")
    if not _is_valid_polydata(bone_model):
        return _empty_result("bone_model is empty or invalid")
    if not _is_valid_polydata(screw_model):
        return _empty_result("screw_model is empty or invalid")

    hu_min = float(hu_min)
    hu_max = float(hu_max)
    if hu_max <= hu_min:
        return _empty_result("hu_max must be greater than hu_min")

    contact_distance_mm = max(float(contact_distance_mm), 0.0)
    safe_distance_mm = max(float(safe_distance_mm), 1e-6)

    contact_hu = _sample_contact_hu_values(
        sitk_image=sitk_image,
        screw_model=screw_model,
        contact_distance_mm=contact_distance_mm,
    )

    contact_voxel_count = int(contact_hu.size)
    if contact_voxel_count > 0:
        normalized_hu = np.clip((contact_hu - hu_min) / (hu_max - hu_min), 0.0, 1.0)
        hu_weighted_contact_score = float(np.mean(normalized_hu))
        cortical_mask = contact_hu >= float(cortical_hu_threshold)
        cortical_voxel_count = int(np.count_nonzero(cortical_mask))
        cortical_support_ratio = float(cortical_voxel_count) / float(contact_voxel_count)
        mean_contact_hu = float(np.mean(contact_hu))
        max_contact_hu = float(np.max(contact_hu))
        min_contact_hu = float(np.min(contact_hu))
    else:
        hu_weighted_contact_score = 0.0
        cortical_voxel_count = 0
        cortical_support_ratio = 0.0
        mean_contact_hu = 0.0
        max_contact_hu = 0.0
        min_contact_hu = 0.0

    safety_distance_score, min_distance, outside_count = _compute_safety_distance_score(
        bone_model=bone_model,
        screw_model=screw_model,
        safe_distance_mm=safe_distance_mm,
    )

    mechanical_score = (
        0.5 * hu_weighted_contact_score
        + 0.3 * cortical_support_ratio
        + 0.2 * safety_distance_score
    )
    mechanical_score = _clip01(mechanical_score)

    pullout_metrics = _compute_pullout_metrics(
        sitk_image=sitk_image,
        bone_model=bone_model,
        screw_model=screw_model,
        hu_min=hu_min,
        hu_max=hu_max,
        cortical_support_ratio=cortical_support_ratio,
    )

    result = {
        "mechanical_score": mechanical_score,
        "hu_weighted_contact_score": _clip01(hu_weighted_contact_score),
        "cortical_support_ratio": _clip01(cortical_support_ratio),
        "safety_distance_score": _clip01(safety_distance_score),
        "mean_contact_hu": mean_contact_hu,
        "max_contact_hu": max_contact_hu,
        "min_contact_hu": min_contact_hu,
        "contact_voxel_count": contact_voxel_count,
        "cortical_voxel_count": cortical_voxel_count,
        "min_distance_to_bone_surface": float(min_distance),
        "risk_level": _risk_level(mechanical_score),
    }

    # 骨外点不改变评分公式，只作为诊断信息返回，便于后续 UI 提示风险原因。
    result["outside_bone_sample_point_count"] = int(outside_count)
    result["outside_bone_sample_point_count"] = int(outside_count)
    result.update(pullout_metrics)
    print("[PULLOUT-FORCE] start estimate")
    if estimate_pullout_force is not None:
        pullout_force_result = estimate_pullout_force(
            embedded_length_ratio=result.get("embedded_length_ratio", 0.0),
            embedded_mean_hu=result.get("embedded_mean_hu", 0.0),
            hu_weighted_contact_score=result.get("hu_weighted_contact_score", 0.0),
            cortical_support_ratio=result.get("cortical_support_ratio", 0.0),
            safety_distance_score=result.get("safety_distance_score", 0.0),
            screw_total_length_mm=result.get("screw_total_length_mm", None),
            embedded_length_mm=result.get("embedded_length_mm", None),
            screw_axis=None,
            entry_point=None,
            tip_point=None,
        )
        print("[PULLOUT-FORCE] result:", pullout_force_result)
        result.update(pullout_force_result)
    else:
        print("[PULLOUT-FORCE] result: estimate_pullout_force unavailable")
    print("[LONG-TERM] start estimate")
    if estimate_long_term_stability is not None:
        long_term_result = estimate_long_term_stability(
            pullout_force_index=result.get("pullout_force_index", 0.0),
            mechanical_score=result.get("mechanical_score", 0.0),
            embedded_length_ratio=result.get("embedded_length_ratio", 0.0),
            cortical_support_ratio=result.get("cortical_support_ratio", 0.0),
            safety_distance_score=result.get("safety_distance_score", 0.0),
        )
        print("[LONG-TERM] result:", long_term_result)
        result.update(long_term_result)
    else:
        print("[LONG-TERM] result: estimate_long_term_stability unavailable")
    print("[PULLOUT] screw_total_length_mm:", result["screw_total_length_mm"])
    print("[PULLOUT] embedded_length_mm:", result["embedded_length_mm"])
    print("[PULLOUT] embedded_length_ratio:", result["embedded_length_ratio"])
    print("[PULLOUT] embedded_mean_hu:", result["embedded_mean_hu"])
    print("[PULLOUT] pullout_resistance_score:", result["pullout_resistance_score"])
    print("[PULLOUT] pullout_risk_level:", result["pullout_risk_level"])
    return result
