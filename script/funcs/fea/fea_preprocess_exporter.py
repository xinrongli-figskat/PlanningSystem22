"""有限元拔出模拟前处理数据导出。

本模块只导出 JSON 前处理数据包，不调用 Abaqus，不生成 inp/odb 文件，
不进行网格划分，也不修改骨模型或螺钉模型。
"""

from __future__ import annotations

import json
import os
import time

try:
    from funcs.fea.abaqus_inp_template_generator import generate_abaqus_pullout_inp_template
except Exception:
    try:
        from .abaqus_inp_template_generator import generate_abaqus_pullout_inp_template
    except Exception:
        try:
            import importlib.util
            _inp_path = os.path.join(os.path.dirname(__file__), "abaqus_inp_template_generator.py")
            _inp_spec = importlib.util.spec_from_file_location("abaqus_inp_template_generator", _inp_path)
            _inp_module = importlib.util.module_from_spec(_inp_spec)
            _inp_spec.loader.exec_module(_inp_module)
            generate_abaqus_pullout_inp_template = _inp_module.generate_abaqus_pullout_inp_template
        except Exception:
            generate_abaqus_pullout_inp_template = None

try:
    from funcs.fea.hu_material_mapping import estimate_bone_material_from_hu
except Exception:
    try:
        from .hu_material_mapping import estimate_bone_material_from_hu
    except Exception:
        try:
            import importlib.util
            _hu_path = os.path.join(os.path.dirname(__file__), "hu_material_mapping.py")
            _hu_spec = importlib.util.spec_from_file_location("hu_material_mapping", _hu_path)
            _hu_module = importlib.util.module_from_spec(_hu_spec)
            _hu_spec.loader.exec_module(_hu_module)
            estimate_bone_material_from_hu = _hu_module.estimate_bone_material_from_hu
        except Exception:
            estimate_bone_material_from_hu = None

try:
    from funcs.fea.fea_geometry_exporter import export_fea_geometry_files
except Exception:
    try:
        from .fea_geometry_exporter import export_fea_geometry_files
    except Exception:
        try:
            import importlib.util
            _geo_path = os.path.join(os.path.dirname(__file__), "fea_geometry_exporter.py")
            _geo_spec = importlib.util.spec_from_file_location("fea_geometry_exporter", _geo_path)
            _geo_module = importlib.util.module_from_spec(_geo_spec)
            _geo_spec.loader.exec_module(_geo_module)
            export_fea_geometry_files = _geo_module.export_fea_geometry_files
        except Exception:
            export_fea_geometry_files = None

try:
    from funcs.fea.abaqus_mesh_assembly import build_abaqus_mesh_assembly
except Exception:
    try:
        from .abaqus_mesh_assembly import build_abaqus_mesh_assembly
    except Exception:
        try:
            import importlib.util
            _assembly_path = os.path.join(os.path.dirname(__file__), "abaqus_mesh_assembly.py")
            _assembly_spec = importlib.util.spec_from_file_location("abaqus_mesh_assembly", _assembly_path)
            _assembly_module = importlib.util.module_from_spec(_assembly_spec)
            _assembly_spec.loader.exec_module(_assembly_module)
            build_abaqus_mesh_assembly = _assembly_module.build_abaqus_mesh_assembly
        except Exception:
            build_abaqus_mesh_assembly = None

try:
    from funcs.biomechanics.fea_mesh.stl_to_abaqus_mesh import generate_abaqus_volume_meshes_from_stl_files
except Exception:
    try:
        import importlib.util
        _mesh_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "biomechanics",
            "fea_mesh",
            "stl_to_abaqus_mesh.py",
        )
        _mesh_spec = importlib.util.spec_from_file_location("stl_to_abaqus_mesh", _mesh_path)
        _mesh_module = importlib.util.module_from_spec(_mesh_spec)
        _mesh_spec.loader.exec_module(_mesh_module)
        generate_abaqus_volume_meshes_from_stl_files = _mesh_module.generate_abaqus_volume_meshes_from_stl_files
    except Exception:
        generate_abaqus_volume_meshes_from_stl_files = None


def _json_safe(value):
    """将 NumPy、tuple 等对象转换为 JSON 可序列化的 Python 原生对象。"""
    if value is None:
        return None
    if isinstance(value, (str, bool, int, float)):
        return value
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if hasattr(value, "tolist"):
        try:
            return _json_safe(value.tolist())
        except Exception:
            pass
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    return str(value)


def _get_result_value(result, key):
    """从 result 字典读取字段，缺失时返回 None。"""
    if not isinstance(result, dict):
        return None
    return _json_safe(result.get(key, None))


def _get_mesh_count(model, attr_name, vtk_method):
    """读取 PyVista/VTK 模型点数或面片数。"""
    if model is None:
        return None
    value = getattr(model, attr_name, None)
    if value is not None:
        return _json_safe(value)
    if hasattr(model, vtk_method):
        try:
            return _json_safe(getattr(model, vtk_method)())
        except Exception:
            return None
    return None


def _get_ct_field(sitk_image, method_name):
    """读取 SimpleITK 图像信息，失败时返回 None。"""
    if sitk_image is None or not hasattr(sitk_image, method_name):
        return None
    try:
        return _json_safe(getattr(sitk_image, method_name)())
    except Exception:
        return None


def _safe_number_or_none(value):
    """将参数转换为 float/int 友好的数值，失败时返回 None。"""
    if value is None:
        return None
    try:
        number = float(value)
        if number != number:
            return None
        return number
    except Exception:
        return None


def _get_first_param(source, keys):
    """从参数字典中按多个候选键读取第一个有效数值。"""
    if not isinstance(source, dict):
        return None
    for key in keys:
        if key in source:
            value = _safe_number_or_none(source.get(key))
            if value is not None:
                return value
    return None


def _get_field_data_number(model, key):
    """从 PyVista field_data 中读取螺钉设计参数。"""
    if model is None or not hasattr(model, "field_data"):
        return None
    try:
        field_data = model.field_data
        if key not in field_data:
            return None
        value = field_data[key]
        if hasattr(value, "__len__") and len(value) > 0:
            value = value[0]
        return _safe_number_or_none(value)
    except Exception:
        return None


def _read_screw_design_params_from_model(screw_model):
    """从螺钉模型属性或 field_data 中读取设计器参数。"""
    if screw_model is None:
        return None
    params = getattr(screw_model, "screw_design_params", None)
    if isinstance(params, dict):
        return params

    params = {}
    for key in ["Length", "TopR", "BottomR", "V", "Subdivision", "D", "Ascending", "Chamfering"]:
        value = _get_field_data_number(screw_model, "screw_design_{0}".format(key))
        if value is not None:
            params[key] = value
    return params if params else None


def _build_screw_design_parameters(screw_design_params=None, screw_model=None):
    """整理螺钉设计器参数，并计算直径字段。"""
    source = screw_design_params
    if not isinstance(source, dict):
        source = _read_screw_design_params_from_model(screw_model)
    if not isinstance(source, dict):
        source = {}

    length_mm = _get_first_param(source, ["length_mm", "Length"])
    top_radius_mm = _get_first_param(source, ["top_radius_mm", "TopR"])
    bottom_radius_mm = _get_first_param(source, ["bottom_radius_mm", "BottomR"])
    thread_advance_parameter = _get_first_param(source, ["thread_advance_parameter", "V"])
    thread_subdivision = _get_first_param(source, ["thread_subdivision", "Subdivision"])
    thread_width_mm = _get_first_param(source, ["thread_width_mm", "D"])
    ascending_chamfer = _get_first_param(source, ["ascending_chamfer", "Ascending"])
    thread_chamfer = _get_first_param(source, ["thread_chamfer", "Chamfering"])

    if thread_subdivision is not None:
        thread_subdivision = int(thread_subdivision)

    top_diameter_mm = 2.0 * top_radius_mm if top_radius_mm is not None else None
    bottom_diameter_mm = 2.0 * bottom_radius_mm if bottom_radius_mm is not None else None
    if top_diameter_mm is not None and bottom_diameter_mm is not None:
        mean_diameter_mm = (top_diameter_mm + bottom_diameter_mm) / 2.0
    else:
        mean_diameter_mm = None

    return {
        "length_mm": _json_safe(length_mm),
        "top_radius_mm": _json_safe(top_radius_mm),
        "bottom_radius_mm": _json_safe(bottom_radius_mm),
        "top_diameter_mm": _json_safe(top_diameter_mm),
        "bottom_diameter_mm": _json_safe(bottom_diameter_mm),
        "mean_diameter_mm": _json_safe(mean_diameter_mm),
        "thread_advance_parameter": _json_safe(thread_advance_parameter),
        "thread_subdivision": _json_safe(thread_subdivision),
        "thread_width_mm": _json_safe(thread_width_mm),
        "ascending_chamfer": _json_safe(ascending_chamfer),
        "thread_chamfer": _json_safe(thread_chamfer),
        "parameter_source": "screw_designer",
    }


def _compute_screw_axis_geometry(screw_model):
    """通过 PCA/SVD 估计螺钉中心、主轴、入口点和尖端点。"""
    empty_geometry = {
        "screw_center": None,
        "screw_axis_vector": None,
        "screw_entry_point": None,
        "screw_tip_point": None,
        "pullout_load_direction": None,
    }
    if screw_model is None or not hasattr(screw_model, "points"):
        return empty_geometry

    try:
        import numpy as np

        points = np.asarray(screw_model.points, dtype=float)
        if points.ndim != 2 or points.shape[0] < 2 or points.shape[1] != 3:
            return empty_geometry

        center = points.mean(axis=0)
        centered = points - center
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        axis = vh[0]
        axis_norm = np.linalg.norm(axis)
        if axis_norm <= 1e-8:
            return empty_geometry
        axis = axis / axis_norm

        projections = centered.dot(axis)
        entry_point = points[int(np.argmin(projections))]
        tip_point = points[int(np.argmax(projections))]

        return {
            "screw_center": _json_safe(center),
            "screw_axis_vector": _json_safe(axis),
            "screw_entry_point": _json_safe(entry_point),
            "screw_tip_point": _json_safe(tip_point),
            "pullout_load_direction": "screw_axis",
        }
    except Exception:
        return empty_geometry


def export_fea_preprocess_data(
    result,
    sitk_image=None,
    bone_model=None,
    screw_model=None,
    output_dir="result",
    screw_design_params=None,
):
    """导出有限元拔出模拟前处理 JSON 数据包。

    返回:
        成功时返回 JSON 文件路径；失败时返回 None。
    """
    print("[FEA-PREPROCESS] start export")
    try:
        os.makedirs(output_dir, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(
            output_dir,
            "fea_preprocess_{0}.json".format(timestamp),
        )
        geometry_output_dir = os.path.join(output_dir, "fea_geometry")
        if export_fea_geometry_files is not None:
            geometry_files = export_fea_geometry_files(
                bone_model=bone_model,
                screw_model=screw_model,
                output_dir=geometry_output_dir,
                timestamp=timestamp,
            )
        else:
            geometry_files = {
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
        screw_axis_geometry = _compute_screw_axis_geometry(screw_model)
        screw_design_parameters = _build_screw_design_parameters(
            screw_design_params=screw_design_params,
            screw_model=screw_model,
        )
        embedded_mean_hu = _get_result_value(result, "embedded_mean_hu")
        if estimate_bone_material_from_hu is not None:
            material_mapping = estimate_bone_material_from_hu(embedded_mean_hu)
        else:
            material_mapping = {
                "hu_value": embedded_mean_hu,
                "apparent_density_kg_m3": None,
                "apparent_density_g_cm3": None,
                "elastic_modulus_mpa": None,
                "poisson_ratio": 0.30,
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
        mesh_output_dir = os.path.join(output_dir, "fea_mesh")
        if generate_abaqus_volume_meshes_from_stl_files is not None:
            try:
                mesh_info = generate_abaqus_volume_meshes_from_stl_files(
                    bone_stl_path=geometry_files.get("bone_stl_path"),
                    screw_stl_path=geometry_files.get("screw_stl_path"),
                    output_dir=mesh_output_dir,
                )
            except Exception as mesh_exc:
                print("[FEA-MESH] generation failed:", mesh_exc)
                mesh_info = {
                    "bone_mesh_status": "failed",
                    "screw_mesh_status": "failed",
                    "bone_element_type": None,
                    "screw_element_type": None,
                    "node_number": 0,
                    "element_number": 0,
                    "mesh_quality": None,
                    "created_time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "overall_mesh_status": "failed",
                    "message": str(mesh_exc),
                }
        else:
            mesh_info = {
                "bone_mesh_status": "failed",
                "screw_mesh_status": "failed",
                "bone_element_type": None,
                "screw_element_type": None,
                "node_number": 0,
                "element_number": 0,
                "mesh_quality": None,
                "created_time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "overall_mesh_status": "failed",
                "message": "FEA mesh module is unavailable",
            }

        mesh_status = mesh_info.get("overall_mesh_status", "failed")
        geometry_files["volumetric_mesh_status"] = mesh_status
        geometry_files["bone_mesh_path"] = mesh_info.get("bone_mesh", {}).get("output_path")
        geometry_files["screw_mesh_path"] = mesh_info.get("screw_mesh", {}).get("output_path")
        geometry_files["mesh_info_path"] = os.path.join(mesh_output_dir, "mesh_info.json")
        if build_abaqus_mesh_assembly is not None:
            mesh_assembly = build_abaqus_mesh_assembly(
                bone_mesh_path=geometry_files.get("bone_mesh_path"),
                screw_mesh_path=geometry_files.get("screw_mesh_path"),
                template_dir=output_dir,
            )
        else:
            mesh_assembly = {
                "bone_include": False,
                "screw_include": False,
                "status": "failed",
                "bone_include_path": None,
                "screw_include_path": None,
                "include_block": "** Abaqus mesh assembly module unavailable",
                "part_generation_status": "failed",
                "bone_part_path": None,
                "screw_part_path": None,
                "bone_part_node_count": 0,
                "bone_part_c3d4_count": 0,
                "screw_part_node_count": 0,
                "screw_part_c3d4_count": 0,
                "bone_section_assigned": False,
                "screw_section_assigned": False,
                "abaqus_part_assembly_status": "failed",
            }

        geometry_files["bone_part_path"] = mesh_assembly.get("bone_part_path")
        geometry_files["screw_part_path"] = mesh_assembly.get("screw_part_path")
        geometry_files["part_generation_status"] = mesh_assembly.get("part_generation_status")
        geometry_files["abaqus_part_assembly_status"] = mesh_assembly.get("abaqus_part_assembly_status")

        data = {
            "software_module": "pedicle_screw_fea_preprocess",
            "analysis_type": "static_axial_pullout",
            "solver_target": "Abaqus",
            "created_time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "geometry": {
                "bone_model_points": _get_mesh_count(bone_model, "n_points", "GetNumberOfPoints"),
                "bone_model_faces": _get_mesh_count(bone_model, "n_cells", "GetNumberOfCells"),
                "screw_model_points": _get_mesh_count(screw_model, "n_points", "GetNumberOfPoints"),
                "screw_model_faces": _get_mesh_count(screw_model, "n_cells", "GetNumberOfCells"),
                "screw_total_length_mm": _get_result_value(result, "screw_total_length_mm"),
                "embedded_length_mm": _get_result_value(result, "embedded_length_mm"),
                "embedded_length_ratio": _get_result_value(result, "embedded_length_ratio"),
                "screw_center": screw_axis_geometry["screw_center"],
                "screw_axis_vector": screw_axis_geometry["screw_axis_vector"],
                "screw_entry_point": screw_axis_geometry["screw_entry_point"],
                "screw_tip_point": screw_axis_geometry["screw_tip_point"],
                "pullout_load_direction": screw_axis_geometry["pullout_load_direction"],
            },
            "geometry_files": _json_safe(geometry_files),
            "screw_design_parameters": screw_design_parameters,
            "ct_image": {
                "ct_size": _get_ct_field(sitk_image, "GetSize"),
                "ct_spacing": _get_ct_field(sitk_image, "GetSpacing"),
                "ct_origin": _get_ct_field(sitk_image, "GetOrigin"),
            },
            "material_basis": {
                "material_basis": "CT_HU_based",
                "embedded_mean_hu": embedded_mean_hu,
                "normalized_embedded_hu": _get_result_value(result, "normalized_embedded_hu"),
                "hu_weighted_contact_score": _get_result_value(result, "hu_weighted_contact_score"),
                "cortical_support_ratio": _get_result_value(result, "cortical_support_ratio"),
                "safety_distance_score": _get_result_value(result, "safety_distance_score"),
            },
            "material_mapping": _json_safe(material_mapping),
            "volume_mesh": _json_safe(mesh_info),
            "mesh_assembly": _json_safe(mesh_assembly),
            "stability_results": {
                "mechanical_score": _get_result_value(result, "mechanical_score"),
                "risk_level": _get_result_value(result, "risk_level"),
                "pullout_resistance_score": _get_result_value(result, "pullout_resistance_score"),
                "pullout_risk_level": _get_result_value(result, "pullout_risk_level"),
                "pullout_force_index": _get_result_value(result, "pullout_force_index"),
                "estimated_pullout_force_n": _get_result_value(result, "estimated_pullout_force_n"),
                "pullout_force_level": _get_result_value(result, "pullout_force_level"),
                "pullout_force_risk": _get_result_value(result, "pullout_force_risk"),
                "long_term_stability_score": _get_result_value(result, "long_term_stability_score"),
                "long_term_stability_level": _get_result_value(result, "long_term_stability_level"),
                "long_term_loosening_risk": _get_result_value(result, "long_term_loosening_risk"),
            },
            "fea_status": {
                "mesh_status": mesh_status,
                "part_generation_status": mesh_assembly.get("part_generation_status"),
                "abaqus_part_assembly_status": mesh_assembly.get("abaqus_part_assembly_status"),
                "bone_section_assigned": mesh_assembly.get("bone_section_assigned"),
                "screw_section_assigned": mesh_assembly.get("screw_section_assigned"),
                "material_mapping_status": "pending",
                "contact_definition_status": "pending",
                "boundary_condition_status": "pending",
                "load_definition_status": "pending",
                "inp_generation_status": "not_started",
                "solver_execution_status": "not_started",
            },
            "fea_required_next_steps": [
                "Generate volumetric mesh from bone and screw models",
                "Assign CT-HU based material properties",
                "Define screw-bone contact interface",
                "Define boundary conditions",
                "Define axial pullout load along screw axis",
                "Generate Abaqus inp file",
                "Run Abaqus solver",
                "Import stress, strain and SED results",
            ],
            "note": (
                "This JSON file is a finite element preprocessing data package. "
                "It does not represent completed Abaqus simulation results."
            ),
        }

        print("[FEA-PREPROCESS] output path:", output_path)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print("[FEA-PREPROCESS] export done")
        if generate_abaqus_pullout_inp_template is not None:
            generate_abaqus_pullout_inp_template(
                fea_json_path=output_path,
                output_dir=output_dir,
            )
        return output_path
    except Exception as exc:
        print("[FEA-PREPROCESS] export failed:", exc)
        return None
