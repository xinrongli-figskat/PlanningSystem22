"""螺钉远期稳定性风险辅助评估算法。

本模块只基于已有影像、几何和力学评分结果进行上层综合评分，
不重新进行 CT 采样，不重新计算骨模型距离，不重新处理螺钉模型，
不进行有限元求解。结果属于远期稳定性风险参考评分，不代表真实
术后随访结论。
"""

from __future__ import annotations

import math


def _safe_float(value, default=0.0):
    """将输入安全转换为 float，无法转换时返回默认值。"""
    if value is None:
        return float(default)
    try:
        converted = float(value)
    except Exception:
        return float(default)
    if not math.isfinite(converted):
        return float(default)
    return converted


def _clip01(value):
    """将输入限制在 0 到 1 之间。"""
    value = _safe_float(value, 0.0)
    return max(0.0, min(1.0, value))


def _long_term_stability_level(score):
    """根据远期稳定性评分返回稳定性等级。"""
    if score >= 0.75:
        return "high"
    if score >= 0.45:
        return "medium"
    return "low"


def _long_term_loosening_risk(score):
    """根据远期稳定性评分返回远期松动风险等级。"""
    if score >= 0.75:
        return "low"
    if score >= 0.45:
        return "medium"
    return "high"


def _long_term_comment(loosening_risk):
    """根据远期松动风险等级生成中文说明。"""
    if loosening_risk == "high":
        return (
            "当前螺钉远期稳定性评分较低，提示远期松动风险较高。可能原因包括"
            "抗拔出能力偏弱、螺钉周围骨密度不足、皮质骨支撑比例偏低、骨内"
            "包埋比例不足或骨壁安全裕度不足。该结果为基于影像和几何特征的"
            "风险评分，不代表真实术后随访结论。"
        )
    if loosening_risk == "medium":
        return (
            "当前螺钉远期稳定性处于中等水平，建议结合螺钉路径、骨密度分布、"
            "骨壁安全距离及后续有限元分析进一步复核。该结果为参考风险评分，"
            "不代表真实术后随访结论。"
        )
    return (
        "当前螺钉远期稳定性评分较高，提示其骨内固定条件和抗拔出能力相对"
        "较好。该结果仍属于影像和几何特征驱动的参考评分，可进一步通过"
        "有限元分析或临床随访数据验证。"
    )


def _default_result(comment):
    """构造异常情况下的完整默认结果。"""
    return {
        "long_term_stability_score": 0.0,
        "long_term_stability_level": "low",
        "long_term_loosening_risk": "high",
        "long_term_risk_comment": comment,
        "long_term_model": "image_geometry_score_based",
        "long_term_is_reference_score": True,
        "long_term_fea_note": (
            "该评分可作为后续Abaqus循环载荷或螺钉-骨界面稳定性有限元分析的前处理参考。"
        ),
    }


def estimate_long_term_stability(
    pullout_force_index,
    mechanical_score,
    embedded_length_ratio,
    cortical_support_ratio,
    safety_distance_score,
):
    """估算螺钉远期稳定性风险参考评分。

    该函数只使用已有评分字段进行综合，不代表真实临床远期松动预测，
    也不是骨重建仿真或有限元求解结果。
    """
    try:
        pullout_force_index = _clip01(pullout_force_index)
        mechanical_score = _clip01(mechanical_score)
        embedded_length_ratio = _clip01(embedded_length_ratio)
        cortical_support_ratio = _clip01(cortical_support_ratio)
        safety_distance_score = _clip01(safety_distance_score)

        long_term_stability_score = (
            0.30 * pullout_force_index
            + 0.25 * mechanical_score
            + 0.20 * embedded_length_ratio
            + 0.15 * cortical_support_ratio
            + 0.10 * safety_distance_score
        )
        long_term_stability_score = _clip01(long_term_stability_score)

        long_term_stability_level = _long_term_stability_level(long_term_stability_score)
        long_term_loosening_risk = _long_term_loosening_risk(long_term_stability_score)
        long_term_risk_comment = _long_term_comment(long_term_loosening_risk)

        result = {
            "long_term_stability_score": long_term_stability_score,
            "long_term_stability_level": long_term_stability_level,
            "long_term_loosening_risk": long_term_loosening_risk,
            "long_term_risk_comment": long_term_risk_comment,
            "long_term_model": "image_geometry_score_based",
            "long_term_is_reference_score": True,
            "long_term_fea_note": (
                "该评分可作为后续Abaqus循环载荷或螺钉-骨界面稳定性有限元分析的前处理参考。"
            ),
        }

        print("[LONG-TERM] stability_score:", long_term_stability_score)
        print("[LONG-TERM] stability_level:", long_term_stability_level)
        print("[LONG-TERM] loosening_risk:", long_term_loosening_risk)
        return result
    except Exception as exc:
        comment = (
            "远期稳定性风险评分过程中出现异常，已返回默认结果。该结果为参考风险评分，"
            "不代表真实术后随访结论。异常信息：{0}"
        ).format(str(exc))
        result = _default_result(comment)
        print("[LONG-TERM] stability_score:", result["long_term_stability_score"])
        print("[LONG-TERM] stability_level:", result["long_term_stability_level"])
        print("[LONG-TERM] loosening_risk:", result["long_term_loosening_risk"])
        return result


if __name__ == "__main__":
    result = estimate_long_term_stability(
        pullout_force_index=0.2793,
        mechanical_score=0.1100,
        embedded_length_ratio=0.5707,
        cortical_support_ratio=0.0606,
        safety_distance_score=0.0006,
    )
    print(result)
