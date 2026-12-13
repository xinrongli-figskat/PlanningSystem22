"""FEA 几何模型表面文件导出模块。

本模块只导出骨模型和螺钉模型的 STL 表面文件，不生成体网格，
不生成 Abaqus 节点/单元，也不调用 Abaqus。
"""

from __future__ import annotations

import os
import time


def _empty_geometry_files():
    """返回默认几何文件导出结果。"""
    return {
        "bone_stl_path": None,
        "screw_stl_path": None,
        "bone_file_format": "stl",
        "screw_file_format": "stl",
        "geometry_export_status": "failed",
        "volumetric_mesh_status": "not_generated",
        "mesh_generation_note": (
            "STL surface models exported for later tetrahedral meshing. "
            "No volumetric mesh has been generated in current stage."
        ),
    }


def _save_model_as_stl(model, file_path, label):
    """保存单个 PyVista/VTK 表面模型为 STL，失败时返回 None。"""
    if model is None:
        return None
    try:
        if hasattr(model, "save"):
            model.save(file_path)
            return file_path
        print("[FEA-GEOMETRY] {0} export failed: model has no save method".format(label))
        return None
    except Exception as exc:
        print("[FEA-GEOMETRY] {0} export failed:".format(label), exc)
        return None


def export_fea_geometry_files(
    bone_model=None,
    screw_model=None,
    output_dir="result/fea_geometry",
    timestamp=None,
):
    """导出 FEA 前处理所需的骨模型和螺钉模型 STL 表面文件。

    返回:
        包含 STL 路径、导出状态和体网格状态说明的字典。
    """
    print("[FEA-GEOMETRY] start export")
    result = _empty_geometry_files()
    try:
        os.makedirs(output_dir, exist_ok=True)
        if timestamp is None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")

        bone_path = os.path.join(output_dir, "bone_model_{0}.stl".format(timestamp))
        screw_path = os.path.join(output_dir, "screw_model_{0}.stl".format(timestamp))

        saved_bone_path = _save_model_as_stl(bone_model, bone_path, "bone")
        saved_screw_path = _save_model_as_stl(screw_model, screw_path, "screw")

        if saved_bone_path and saved_screw_path:
            status = "exported"
        elif saved_bone_path or saved_screw_path:
            status = "partial"
        else:
            status = "failed"

        result.update({
            "bone_stl_path": saved_bone_path,
            "screw_stl_path": saved_screw_path,
            "geometry_export_status": status,
        })

        print("[FEA-GEOMETRY] bone stl path:", result["bone_stl_path"])
        print("[FEA-GEOMETRY] screw stl path:", result["screw_stl_path"])
        print("[FEA-GEOMETRY] export status:", result["geometry_export_status"])
        return result
    except Exception as exc:
        print("[FEA-GEOMETRY] export failed:", exc)
        print("[FEA-GEOMETRY] bone stl path:", result["bone_stl_path"])
        print("[FEA-GEOMETRY] screw stl path:", result["screw_stl_path"])
        print("[FEA-GEOMETRY] export status:", result["geometry_export_status"])
        return result
