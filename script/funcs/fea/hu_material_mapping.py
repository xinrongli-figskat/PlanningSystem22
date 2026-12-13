"""CT-HU 骨材料属性映射模块。

本模块用于有限元前处理阶段，根据 CT HU 值估算骨材料参数。
结果属于 HU-based estimated material mapping，不代表真实实测材料参数。
"""

from __future__ import annotations


def _safe_float(value, default=None):
    """安全转换为 float，失败时返回默认值。"""
    if value is None:
        return default
    try:
        number = float(value)
        if number != number:
            return default
        return number
    except Exception:
        return default


def _default_result(hu_value=None, poisson_ratio=0.30):
    """返回安全默认结果，保证调用方不会因异常崩溃。"""
    return {
        "hu_value": hu_value,
        "apparent_density_kg_m3": None,
        "apparent_density_g_cm3": None,
        "elastic_modulus_mpa": None,
        "poisson_ratio": poisson_ratio,
        "mapping_method": "lumbar_spine_hu_density_modulus",
        "density_formula": "rho_app_kg_m3 = 47 + 1.122 * HU",
        "elastic_modulus_formula": "E_MPa = 4730 * rho_app_g_cm3 ** 1.56",
        "mapping_reference": "Greve et al. 2022; Rayudu et al. 2022",
        "calibration_warning": (
            "HU-based modulus mapping is scanner- and protocol-dependent; "
            "QCT calibration is recommended for quantitative FE analysis."
        ),
        "is_estimated_material": True,
    }


def estimate_bone_material_from_hu(
    hu_value,
    poisson_ratio=0.30,
):
    """根据 CT HU 值估算骨表观密度与弹性模量。

    公式:
        rho_app_kg_m3 = 47 + 1.122 * HU
        rho_app_g_cm3 = rho_app_kg_m3 / 1000.0
        E_MPa = 4730 * rho_app_g_cm3 ** 1.56
        nu = 0.30
    """
    print("[HU-MATERIAL] start mapping")
    try:
        hu = _safe_float(hu_value, default=None)
        nu = _safe_float(poisson_ratio, default=0.30)
        if nu is None:
            nu = 0.30

        if hu is None:
            result = _default_result(hu_value=None, poisson_ratio=nu)
            print("[HU-MATERIAL] hu:", result["hu_value"])
            print("[HU-MATERIAL] apparent_density_kg_m3:", result["apparent_density_kg_m3"])
            print("[HU-MATERIAL] elastic_modulus_mpa:", result["elastic_modulus_mpa"])
            print("[HU-MATERIAL] mapping done")
            return result

        apparent_density_kg_m3 = 47.0 + 1.122 * hu
        if apparent_density_kg_m3 < 0.0:
            apparent_density_kg_m3 = 0.0

        apparent_density_g_cm3 = apparent_density_kg_m3 / 1000.0
        elastic_modulus_mpa = 4730.0 * (apparent_density_g_cm3 ** 1.56)
        if elastic_modulus_mpa < 0.0:
            elastic_modulus_mpa = 0.0

        result = _default_result(hu_value=hu, poisson_ratio=nu)
        result.update({
            "apparent_density_kg_m3": apparent_density_kg_m3,
            "apparent_density_g_cm3": apparent_density_g_cm3,
            "elastic_modulus_mpa": elastic_modulus_mpa,
            "poisson_ratio": nu,
        })

        print("[HU-MATERIAL] hu:", result["hu_value"])
        print("[HU-MATERIAL] apparent_density_kg_m3:", result["apparent_density_kg_m3"])
        print("[HU-MATERIAL] elastic_modulus_mpa:", result["elastic_modulus_mpa"])
        print("[HU-MATERIAL] mapping done")
        return result
    except Exception as exc:
        print("[HU-MATERIAL] mapping failed:", exc)
        result = _default_result(hu_value=None, poisson_ratio=0.30)
        print("[HU-MATERIAL] mapping done")
        return result


if __name__ == "__main__":
    result = estimate_bone_material_from_hu(347.6842105263158)
    print(result)
