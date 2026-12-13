"""基于 CT-HU 骨密度与骨内包埋长度的螺钉拔出力估算。

本模块只做影像-几何-经验模型的拔出力估算，不进行真实有限元求解，
不调用 Abaqus，也不生成 inp 文件。返回结果中预留有限元分析字段，
便于后续接入 Abaqus 等软件进行静态轴向拔出模拟。
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

try:
    from funcs.biomechanics.pullout_surrogate_model import estimate_pullout_force_varghese_surrogate
except Exception:
    try:
        from .pullout_surrogate_model import estimate_pullout_force_varghese_surrogate
    except Exception:
        try:
            import importlib.util
            import os

            _surrogate_path = os.path.join(os.path.dirname(__file__), "pullout_surrogate_model.py")
            _surrogate_spec = importlib.util.spec_from_file_location(
                "pullout_surrogate_model",
                _surrogate_path,
            )
            _surrogate_module = importlib.util.module_from_spec(_surrogate_spec)
            _surrogate_spec.loader.exec_module(_surrogate_module)
            estimate_pullout_force_varghese_surrogate = (
                _surrogate_module.estimate_pullout_force_varghese_surrogate
            )
        except Exception:
            estimate_pullout_force_varghese_surrogate = None


DEFAULT_FORCE_MIN_N = 200.0
DEFAULT_FORCE_MAX_N = 1500.0


def _safe_float(value: Any, default: float = 0.0) -> float:
    """将输入尽量转换为浮点数，失败时返回默认值。"""
    if value is None:
        return None if default is None else float(default)
    try:
        converted = float(value)
    except Exception:
        return None if default is None else float(default)
    if not math.isfinite(converted):
        return None if default is None else float(default)
    return converted


def _clip01(value: Any) -> float:
    """将数值限制在 0 到 1 之间。"""
    value = _safe_float(value, 0.0)
    return max(0.0, min(1.0, value))


def _safe_vector(value: Any) -> Optional[list]:
    """将方向或点坐标整理为普通 list，无法转换时保留 None。"""
    if value is None:
        return None
    try:
        if isinstance(value, (str, bytes)):
            return None
        items = list(value)
        vector = [_safe_float(item, None) for item in items]
    except Exception:
        return None
    if len(vector) == 0:
        return None
    for item in vector:
        if item is None or not math.isfinite(item):
            return None
    return vector


def _force_level(pullout_force_index: float) -> str:
    """根据拔出力估算指数给出抗拔出能力等级。"""
    if pullout_force_index >= 0.75:
        return "high"
    if pullout_force_index >= 0.45:
        return "medium"
    return "low"


def _force_risk(pullout_force_index: float) -> str:
    """根据拔出力估算指数给出拔出风险等级。"""
    if pullout_force_index >= 0.75:
        return "low"
    if pullout_force_index >= 0.45:
        return "medium"
    return "high"


def _comment_for_risk(pullout_force_risk: str) -> str:
    """根据风险等级生成中文解释说明。"""
    if pullout_force_risk == "high":
        return (
            "当前螺钉骨内包埋比例、骨内 HU、HU 加权接触质量或皮质骨支撑不足，"
            "参考拔出力估算值较低，提示抗拔出能力偏弱。该结果为影像特征驱动的"
            "相对估算结果，后续可结合 Abaqus 有限元拔出模拟进一步验证。"
        )
    if pullout_force_risk == "medium":
        return (
            "当前螺钉抗拔出能力处于中等水平，建议结合骨壁安全距离、骨密度分布"
            "和螺钉路径进一步复核。该结果可作为后续 Abaqus 有限元拔出模拟的"
            "前处理参考。"
        )
    return (
        "当前螺钉骨内包埋比例、骨内 HU 和骨性支撑条件较好，参考拔出力估算值"
        "较高，提示抗拔出能力相对较强。该结果仍属于影像特征驱动的估算结果，"
        "可进一步通过有限元分析或实验进行验证。"
    )


def _build_default_result(
    comment: str,
    screw_axis: Any = None,
    entry_point: Any = None,
    tip_point: Any = None,
    screw_total_length_mm: Any = None,
    embedded_length_mm: Any = None,
    embedded_length_ratio: Any = 0.0,
) -> Dict[str, Any]:
    """构造默认返回结果，保证异常情况下字段完整。"""
    return {
        "pullout_force_index": 0.0,
        "estimated_pullout_force_n": 0.0,
        "pullout_force_level": "low",
        "pullout_force_risk": "high",
        "pullout_force_comment": comment,
        "normalized_embedded_hu": 0.0,
        "fea_ready": True,
        "fea_analysis_type": "static_axial_pullout",
        "fea_solver_target": "Abaqus",
        "fea_load_direction": "screw_axis",
        "fea_load_direction_vector": _safe_vector(screw_axis),
        "fea_entry_point": _safe_vector(entry_point),
        "fea_tip_point": _safe_vector(tip_point),
        "fea_screw_total_length_mm": screw_total_length_mm,
        "fea_embedded_length_mm": embedded_length_mm,
        "fea_embedded_length_ratio": _clip01(embedded_length_ratio),
        "fea_material_basis": "CT_HU_based",
        "fea_required_geometry": [
            "bone_model",
            "screw_model",
            "screw_axis",
            "entry_point",
            "tip_point",
            "contact_region",
        ],
        "fea_required_material_data": [
            "embedded_mean_hu",
            "hu_weighted_contact_score",
            "cortical_support_ratio",
        ],
        "fea_boundary_condition_status": "to_be_defined",
        "fea_contact_definition_status": "to_be_defined",
        "fea_export_note": (
            "当前结果为影像特征驱动的拔出力估算结果，已预留Abaqus有限元拔出模拟"
            "所需的几何、材料和载荷方向字段。"
        ),
    }


def _add_varghese_surrogate_result(result, embedded_mean_hu, embedded_length_ratio):
    """Append Varghese 2016 surrogate result without changing legacy fields."""
    result["legacy_heuristic_pullout_force_n"] = result.get("estimated_pullout_force_n")
    result["legacy_heuristic_model_note"] = (
        "Legacy image-based heuristic mapping model. Not experimentally calibrated."
    )

    if estimate_pullout_force_varghese_surrogate is None:
        result.update({
            "surrogate_pullout_force_n": None,
            "surrogate_error_message": "Varghese surrogate model is not available.",
        })
        return result

    try:
        density_kg_m3 = 47.0 + 1.122 * _safe_float(embedded_mean_hu, 0.0)
        insertion_depth_percent = _clip01(embedded_length_ratio) * 100.0
        insertion_angle_deg = 0.0
        reinsertion = 0

        print("[PULLOUT-SURROGATE] start")
        print("[PULLOUT-SURROGATE] density_kg_m3:", density_kg_m3)
        print("[PULLOUT-SURROGATE] insertion_depth_percent:", insertion_depth_percent)

        surrogate_result = estimate_pullout_force_varghese_surrogate(
            density_kg_m3=density_kg_m3,
            insertion_depth_percent=insertion_depth_percent,
            insertion_angle_deg=insertion_angle_deg,
            reinsertion=reinsertion,
        )

        result.update({
            "surrogate_pullout_force_n": surrogate_result.get("estimated_pullout_force_n"),
            "surrogate_pullout_model_type": surrogate_result.get("pullout_model_type"),
            "surrogate_reference": surrogate_result.get("reference"),
            "surrogate_limitation": surrogate_result.get("limitation"),
            "surrogate_input_density_kg_m3": surrogate_result.get("density_kg_m3"),
            "surrogate_input_insertion_depth_percent": surrogate_result.get("insertion_depth_percent"),
            "surrogate_input_angle_deg": surrogate_result.get("insertion_angle_deg"),
            "surrogate_input_reinsertion": surrogate_result.get("reinsertion"),
            "surrogate_input_clipped": surrogate_result.get("input_clipped"),
            "surrogate_exact_match": surrogate_result.get("exact_match"),
            "surrogate_prediction_note": surrogate_result.get("prediction_note"),
            "surrogate_source_dataset": surrogate_result.get("source_dataset"),
        })

        print("[PULLOUT-SURROGATE] surrogate_pullout_force_n:", result.get("surrogate_pullout_force_n"))
        print("[PULLOUT-SURROGATE] input_clipped:", result.get("surrogate_input_clipped"))
        print("[PULLOUT-SURROGATE] done")
        return result
    except Exception as exc:
        result.update({
            "surrogate_pullout_force_n": None,
            "surrogate_error_message": str(exc),
        })
        print("[PULLOUT-SURROGATE] surrogate_pullout_force_n:", None)
        print("[PULLOUT-SURROGATE] input_clipped:", None)
        print("[PULLOUT-SURROGATE] done")
        return result


def estimate_pullout_force(
    embedded_length_ratio,
    embedded_mean_hu,
    hu_weighted_contact_score,
    cortical_support_ratio,
    safety_distance_score,
    screw_total_length_mm=None,
    embedded_length_mm=None,
    screw_axis=None,
    entry_point=None,
    tip_point=None,
    hu_min=-200,
    hu_max=2000,
    force_min_n=200,
    force_max_n=1500,
):
    """估算螺钉拔出力指数和参考拔出力。

    注意：该函数输出的是基于 CT-HU、骨内包埋长度和接触质量的经验估算结果，
    不是真实实验测量值，也不是 Abaqus 或其他有限元软件的求解结果。
    """
    try:
        embedded_length_ratio = _clip01(embedded_length_ratio)
        embedded_mean_hu = _safe_float(embedded_mean_hu, 0.0)
        hu_weighted_contact_score = _clip01(hu_weighted_contact_score)
        cortical_support_ratio = _clip01(cortical_support_ratio)
        safety_distance_score = _clip01(safety_distance_score)

        hu_min = _safe_float(hu_min, -200.0)
        hu_max = _safe_float(hu_max, 2000.0)
        if hu_max <= hu_min:
            hu_min = -200.0
            hu_max = 2000.0

        force_min_n = _safe_float(force_min_n, DEFAULT_FORCE_MIN_N)
        force_max_n = _safe_float(force_max_n, DEFAULT_FORCE_MAX_N)
        if force_max_n <= force_min_n:
            force_min_n = DEFAULT_FORCE_MIN_N
            force_max_n = DEFAULT_FORCE_MAX_N

        normalized_embedded_hu = _clip01(
            (embedded_mean_hu - hu_min) / max(hu_max - hu_min, 1e-6)
        )

        pullout_force_index = (
            0.30 * embedded_length_ratio
            + 0.25 * normalized_embedded_hu
            + 0.20 * hu_weighted_contact_score
            + 0.15 * cortical_support_ratio
            + 0.10 * safety_distance_score
        )
        pullout_force_index = _clip01(pullout_force_index)

        estimated_pullout_force_n = (
            force_min_n
            + pullout_force_index * (force_max_n - force_min_n)
        )

        pullout_force_level = _force_level(pullout_force_index)
        pullout_force_risk = _force_risk(pullout_force_index)
        pullout_force_comment = _comment_for_risk(pullout_force_risk)

        result = _build_default_result(
            comment=pullout_force_comment,
            screw_axis=screw_axis,
            entry_point=entry_point,
            tip_point=tip_point,
            screw_total_length_mm=screw_total_length_mm,
            embedded_length_mm=embedded_length_mm,
            embedded_length_ratio=embedded_length_ratio,
        )
        result.update({
            "pullout_force_index": float(pullout_force_index),
            "estimated_pullout_force_n": float(estimated_pullout_force_n),
            "pullout_force_level": pullout_force_level,
            "pullout_force_risk": pullout_force_risk,
            "pullout_force_comment": pullout_force_comment,
            "normalized_embedded_hu": float(normalized_embedded_hu),
            "fea_ready": True,
        })
        _add_varghese_surrogate_result(result, embedded_mean_hu, embedded_length_ratio)

        print("[PULLOUT-FORCE] index:", result["pullout_force_index"])
        print("[PULLOUT-FORCE] estimated_pullout_force_n:", result["estimated_pullout_force_n"])
        print("[PULLOUT-FORCE] level:", result["pullout_force_level"])
        print("[PULLOUT-FORCE] risk:", result["pullout_force_risk"])
        print("[PULLOUT-FORCE] fea_ready:", result["fea_ready"])
        return result
    except Exception as exc:
        comment = (
            "拔出力估算过程中出现异常，已返回默认结果。该结果不是临床真实拔出力，"
            "也不是有限元求解结果。异常信息：{0}"
        ).format(str(exc))
        result = _build_default_result(
            comment=comment,
            screw_axis=screw_axis,
            entry_point=entry_point,
            tip_point=tip_point,
            screw_total_length_mm=screw_total_length_mm,
            embedded_length_mm=embedded_length_mm,
            embedded_length_ratio=embedded_length_ratio,
        )
        print("[PULLOUT-FORCE] index:", result["pullout_force_index"])
        print("[PULLOUT-FORCE] estimated_pullout_force_n:", result["estimated_pullout_force_n"])
        print("[PULLOUT-FORCE] level:", result["pullout_force_level"])
        print("[PULLOUT-FORCE] risk:", result["pullout_force_risk"])
        print("[PULLOUT-FORCE] fea_ready:", result["fea_ready"])
        return result


if __name__ == "__main__":
    result = estimate_pullout_force(
        embedded_length_ratio=0.5808,
        embedded_mean_hu=343.76,
        hu_weighted_contact_score=0.1835,
        cortical_support_ratio=0.0606,
        safety_distance_score=0.0004,
        screw_total_length_mm=60.01,
        embedded_length_mm=34.85,
        screw_axis=[0, 0, 1],
        entry_point=[0, 0, 0],
        tip_point=[0, 0, 60],
    )
    print(result)
