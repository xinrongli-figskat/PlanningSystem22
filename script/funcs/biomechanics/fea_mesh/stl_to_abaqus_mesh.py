"""STL 表面模型到 Abaqus 体网格的自动生成模块。

本模块只完成 STL 读取、四面体体网格生成、网格质量检查和结果保存。
当前阶段不定义 contact、boundary、load，也不调用 Abaqus 求解器。
"""

from __future__ import annotations

import json
import math
import os
import time
from glob import glob


DEFAULT_GEOMETRY_DIR = os.path.join("result", "fea_geometry")
DEFAULT_OUTPUT_DIR = os.path.join("result", "fea_mesh")

try:
    from funcs.biomechanics.fea_mesh.stl_repair import repair_fea_stl_files
except Exception:
    try:
        from .stl_repair import repair_fea_stl_files
    except Exception:
        try:
            import importlib.util
            _repair_path = os.path.join(os.path.dirname(__file__), "stl_repair.py")
            _repair_spec = importlib.util.spec_from_file_location("stl_repair", _repair_path)
            _repair_module = importlib.util.module_from_spec(_repair_spec)
            _repair_spec.loader.exec_module(_repair_module)
            repair_fea_stl_files = _repair_module.repair_fea_stl_files
        except Exception:
            repair_fea_stl_files = None

try:
    from funcs.biomechanics.fea_mesh.screw_simplified import generate_screw_simplified_stl
except Exception:
    try:
        from .screw_simplified import generate_screw_simplified_stl
    except Exception:
        try:
            import importlib.util
            _simplified_path = os.path.join(os.path.dirname(__file__), "screw_simplified.py")
            _simplified_spec = importlib.util.spec_from_file_location("screw_simplified", _simplified_path)
            _simplified_module = importlib.util.module_from_spec(_simplified_spec)
            _simplified_spec.loader.exec_module(_simplified_module)
            generate_screw_simplified_stl = _simplified_module.generate_screw_simplified_stl
        except Exception:
            generate_screw_simplified_stl = None


def _now_text():
    """返回当前时间字符串。"""
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _find_latest_stl(geometry_dir, prefix):
    """在 geometry_dir 中查找指定前缀的最新 STL 文件。"""
    pattern = os.path.join(geometry_dir, "{0}_*.stl".format(prefix))
    files = glob(pattern)
    if not files:
        return None
    files.sort(key=lambda path: os.path.getmtime(path), reverse=True)
    return files[0]


def _empty_mesh_result(name, stl_path, output_path):
    """返回单个模型的默认网格结果。"""
    return {
        "name": name,
        "stl_path": stl_path,
        "output_path": output_path,
        "status": "failed",
        "element_type": None,
        "node_number": 0,
        "element_number": 0,
        "mesh_quality": None,
        "message": "",
    }


def _safe_quality_summary(gmsh_module):
    """读取 gmsh 生成的四面体质量摘要。"""
    try:
        _, element_tags, _ = gmsh_module.model.mesh.getElements(3)
        qualities = []
        for tags in element_tags:
            for tag in tags:
                try:
                    values = gmsh_module.model.mesh.getElementQualities([int(tag)])
                    if values:
                        value = float(values[0])
                        if not math.isnan(value):
                            qualities.append(value)
                except Exception:
                    continue
        if not qualities:
            return None
        return {
            "min": min(qualities),
            "max": max(qualities),
            "mean": sum(qualities) / len(qualities),
        }
    except Exception:
        return None


def _element_type_name(element_order):
    """返回 Abaqus 兼容四面体单元名称。"""
    if int(element_order) == 2:
        return "C3D10"
    return "C3D4"


def _mesh_one_stl_with_gmsh(
    stl_path,
    output_path,
    model_name,
    element_order=1,
    mesh_size=None,
    classify_angle_degrees=40.0,
    force_parametrizable=True,
    apply_tolerance_options=False,
):
    """使用 gmsh 将单个 STL 表面模型转换为 Abaqus inp 体网格。"""
    result = _empty_mesh_result(model_name, stl_path, output_path)
    if not stl_path or not os.path.exists(stl_path):
        result["message"] = "STL file not found"
        return result

    try:
        import gmsh
    except Exception as exc:
        result["message"] = "gmsh Python API is unavailable: {0}".format(exc)
        return result

    initialized = False
    try:
        gmsh.initialize()
        initialized = True
        gmsh.option.setNumber("General.Terminal", 1)
        gmsh.option.setNumber("Mesh.ElementOrder", int(element_order))
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.option.setNumber("Mesh.SaveAll", 1)
        if apply_tolerance_options:
            for option_name, option_value in [
                ("Geometry.Tolerance", 1e-6),
                ("Geometry.ToleranceBoolean", 1e-5),
                ("Mesh.Optimize", 1),
                ("Mesh.OptimizeNetgen", 1),
            ]:
                try:
                    gmsh.option.setNumber(option_name, option_value)
                except Exception:
                    pass
        if mesh_size is not None:
            gmsh.option.setNumber("Mesh.CharacteristicLengthMin", float(mesh_size))
            gmsh.option.setNumber("Mesh.CharacteristicLengthMax", float(mesh_size))

        gmsh.model.add(model_name)
        gmsh.merge(stl_path)

        angle = float(classify_angle_degrees) * math.pi / 180.0
        gmsh.model.mesh.classifySurfaces(angle, True, bool(force_parametrizable), math.pi)
        gmsh.model.mesh.createGeometry()

        surfaces = gmsh.model.getEntities(2)
        if not surfaces:
            result["message"] = "No surface entities were created from STL"
            return result

        surface_tags = [surface[1] for surface in surfaces]
        surface_loop = gmsh.model.geo.addSurfaceLoop(surface_tags)
        volume = gmsh.model.geo.addVolume([surface_loop])
        gmsh.model.geo.synchronize()

        gmsh.model.addPhysicalGroup(3, [volume], 1)
        gmsh.model.setPhysicalName(3, 1, model_name)

        gmsh.model.mesh.generate(3)
        gmsh.write(output_path)

        node_tags, _, _ = gmsh.model.mesh.getNodes()
        _, element_tags, _ = gmsh.model.mesh.getElements(3)
        element_count = sum(len(tags) for tags in element_tags)

        result.update({
            "status": "generated" if element_count > 0 else "failed",
            "element_type": _element_type_name(element_order),
            "node_number": int(len(node_tags)),
            "element_number": int(element_count),
            "mesh_quality": _safe_quality_summary(gmsh),
            "message": "ok" if element_count > 0 else "No volume elements generated",
        })
        return result
    except Exception as exc:
        result["message"] = str(exc)
        return result
    finally:
        if initialized:
            try:
                gmsh.finalize()
            except Exception:
                pass


def _overall_status(bone_result, screw_result):
    """汇总骨模型和螺钉模型体网格状态。"""
    bone_ok = bone_result.get("status") == "generated"
    screw_ok = screw_result.get("status") == "generated"
    if bone_ok and screw_ok:
        return "generated"
    if bone_ok or screw_ok:
        return "partial"
    return "failed"


def _combined_quality(bone_result, screw_result):
    """汇总网格质量摘要。"""
    qualities = []
    for item in [bone_result, screw_result]:
        quality = item.get("mesh_quality")
        if isinstance(quality, dict) and quality.get("mean") is not None:
            qualities.append(quality)
    if not qualities:
        return None
    return {
        "min": min(q["min"] for q in qualities if q.get("min") is not None),
        "max": max(q["max"] for q in qualities if q.get("max") is not None),
        "mean": sum(q["mean"] for q in qualities if q.get("mean") is not None) / len(qualities),
    }


def generate_abaqus_volume_meshes_from_latest_stl(
    geometry_dir=DEFAULT_GEOMETRY_DIR,
    output_dir=DEFAULT_OUTPUT_DIR,
    element_order=1,
    mesh_size=None,
):
    """读取最新骨/螺钉 STL，生成 Abaqus 兼容四面体体网格。

    输出:
        result/fea_mesh/bone_mesh.inp
        result/fea_mesh/screw_mesh.inp
        result/fea_mesh/mesh_info.json
    """
    print("[FEA-MESH] start volume mesh generation")
    os.makedirs(output_dir, exist_ok=True)

    bone_stl = _find_latest_stl(geometry_dir, "bone_model")
    screw_stl = _find_latest_stl(geometry_dir, "screw_model")
    return generate_abaqus_volume_meshes_from_stl_files(
        bone_stl_path=bone_stl,
        screw_stl_path=screw_stl,
        output_dir=output_dir,
        element_order=element_order,
        mesh_size=mesh_size,
    )


def generate_abaqus_volume_meshes_from_stl_files(
    bone_stl_path=None,
    screw_stl_path=None,
    output_dir=DEFAULT_OUTPUT_DIR,
    element_order=1,
    mesh_size=None,
):
    """根据指定骨/螺钉 STL 路径生成 Abaqus 兼容四面体体网格。

    输出:
        result/fea_mesh/bone_mesh.inp
        result/fea_mesh/screw_mesh.inp
        result/fea_mesh/mesh_info.json
    """
    print("[FEA-MESH] start generation")
    os.makedirs(output_dir, exist_ok=True)

    bone_output = os.path.join(output_dir, "bone_mesh.inp")
    screw_output = os.path.join(output_dir, "screw_mesh.inp")
    info_output = os.path.join(output_dir, "mesh_info.json")

    print("[FEA-MESH] bone stl:", bone_stl_path)
    print("[FEA-MESH] screw stl:", screw_stl_path)

    repair_info = None
    repaired_bone_stl_path = bone_stl_path
    repaired_screw_stl_path = screw_stl_path
    if repair_fea_stl_files is not None:
        geometry_dir = os.path.dirname(bone_stl_path or screw_stl_path or DEFAULT_GEOMETRY_DIR)
        repair_output_dir = os.path.join(geometry_dir, "repaired")
        repair_info = repair_fea_stl_files(
            bone_stl_path=bone_stl_path,
            screw_stl_path=screw_stl_path,
            output_dir=repair_output_dir,
        )
        repaired_bone = repair_info.get("bone_repaired_stl_path")
        repaired_screw = repair_info.get("screw_repaired_stl_path")
        repaired_bone_stl_path = repaired_bone
        repaired_screw_stl_path = repaired_screw
    else:
        repair_info = {
            "bone_repair": {"repaired_status": "failed", "message": "STL repair module unavailable"},
            "screw_repair": {"repaired_status": "failed", "message": "STL repair module unavailable"},
            "bone_repaired_stl_path": None,
            "screw_repaired_stl_path": None,
        }
        repaired_bone_stl_path = None
        repaired_screw_stl_path = None

    if repaired_bone_stl_path:
        bone_result = _mesh_one_stl_with_gmsh(
            stl_path=repaired_bone_stl_path,
            output_path=bone_output,
            model_name="Bone",
            element_order=element_order,
            mesh_size=mesh_size,
        )
    else:
        bone_result = _empty_mesh_result("Bone", bone_stl_path, bone_output)
        bone_result["message"] = "repaired STL is not watertight; skipped Gmsh"
    if bone_result.get("status") == "generated":
        print("[FEA-MESH] bone mesh generated")

    screw_cleanup_before = None
    screw_cleanup_after = None
    if isinstance(repair_info, dict):
        screw_repair = repair_info.get("screw_repair", {})
        screw_cleanup_before = screw_repair.get("original_faces")
        screw_cleanup_after = screw_repair.get("repaired_faces")
    print("[SCREW-MESH] original surface count:", screw_cleanup_before)
    print("[SCREW-MESH] after cleanup surface count:", screw_cleanup_after)

    screw_simplified_info = None
    if repaired_screw_stl_path:
        screw_result = _mesh_one_stl_with_gmsh(
            stl_path=repaired_screw_stl_path,
            output_path=screw_output,
            model_name="Screw",
            element_order=element_order,
            mesh_size=mesh_size,
            classify_angle_degrees=80.0,
            force_parametrizable=False,
            apply_tolerance_options=True,
        )
    else:
        screw_result = _empty_mesh_result("Screw", screw_stl_path, screw_output)
        screw_result["message"] = "repaired STL is not watertight; skipped Gmsh"

    if screw_result.get("status") != "generated" and generate_screw_simplified_stl is not None:
        print("[SCREW-MESH] true thread mesh failed, start simplified mode")
        simplified_dir = os.path.dirname(repaired_screw_stl_path or screw_stl_path or output_dir)
        simplified_path = os.path.join(simplified_dir, "screw_simplified.stl")
        screw_simplified_info = generate_screw_simplified_stl(
            input_stl_path=repaired_screw_stl_path or screw_stl_path,
            output_stl_path=simplified_path,
        )
        print("[SCREW-MESH] simplified status:", screw_simplified_info.get("status"))
        print("[SCREW-MESH] simplified surface count:", screw_simplified_info.get("surface_count_after"))
        if screw_simplified_info.get("status") == "generated":
            screw_result = _mesh_one_stl_with_gmsh(
                stl_path=simplified_path,
                output_path=screw_output,
                model_name="Screw",
                element_order=element_order,
                mesh_size=mesh_size,
                classify_angle_degrees=80.0,
                force_parametrizable=False,
                apply_tolerance_options=True,
            )
            if screw_result.get("status") == "generated":
                screw_result["message"] = "generated from simplified screw STL"
                screw_result["simplified_stl_path"] = simplified_path
        elif screw_simplified_info.get("message"):
            screw_result["message"] = "{0}; simplified mode failed: {1}".format(
                screw_result.get("message", ""),
                screw_simplified_info.get("message"),
            )

    if screw_result.get("status") == "generated":
        print("[FEA-MESH] screw mesh generated")
    print("[SCREW-MESH] mesh status:", screw_result.get("status"))
    print("[SCREW-MESH] node number:", screw_result.get("node_number"))
    print("[SCREW-MESH] element number:", screw_result.get("element_number"))

    node_number = int(bone_result.get("node_number", 0)) + int(screw_result.get("node_number", 0))
    element_number = int(bone_result.get("element_number", 0)) + int(screw_result.get("element_number", 0))

    mesh_info = {
        "bone_mesh_status": bone_result.get("status", "failed"),
        "screw_mesh_status": screw_result.get("status", "failed"),
        "bone_element_type": bone_result.get("element_type"),
        "screw_element_type": screw_result.get("element_type"),
        "node_number": node_number,
        "element_number": element_number,
        "mesh_quality": _combined_quality(bone_result, screw_result),
        "created_time": _now_text(),
        "overall_mesh_status": _overall_status(bone_result, screw_result),
        "stl_repair": repair_info,
        "screw_simplified": screw_simplified_info,
        "bone_mesh": bone_result,
        "screw_mesh": screw_result,
        "abaqus_compatibility": "C3D4/C3D10 tetrahedral elements",
        "contact_status": "not_defined",
        "boundary_status": "not_defined",
        "load_status": "not_defined",
        "solver_status": "not_started",
    }

    with open(info_output, "w", encoding="utf-8") as f:
        json.dump(mesh_info, f, ensure_ascii=False, indent=2)

    print("[FEA-MESH] bone mesh status:", mesh_info["bone_mesh_status"])
    print("[FEA-MESH] screw mesh status:", mesh_info["screw_mesh_status"])
    print("[FEA-MESH] node number:", mesh_info["node_number"])
    print("[FEA-MESH] element number:", mesh_info["element_number"])
    print("[FEA-MESH] mesh info path:", info_output)
    print("[FEA-MESH] export done")
    print("[FEA-MESH] done")
    return mesh_info


if __name__ == "__main__":
    generate_abaqus_volume_meshes_from_latest_stl()
