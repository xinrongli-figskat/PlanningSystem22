"""Abaqus 轴向拔出分析 inp 骨架模板生成。

本模块只根据 FEA 前处理 JSON 生成 Abaqus inp 文本模板，不调用 Abaqus，
不生成真实体网格，不定义真实接触面，也不代表可直接求解的有限元模型。
"""

from __future__ import annotations

import json
import os
import time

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


def _safe_get(data, path, default=None):
    """按路径从嵌套字典中读取字段，缺失时返回默认值。"""
    current = data
    for key in path:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def _format_value(value):
    """将 JSON 字段格式化为 inp 注释中的字符串。"""
    if value is None:
        return "None"
    return str(value)


def _format_vector(value):
    """将向量格式化为 [x, y, z]，字段缺失时返回 None。"""
    if value is None:
        return "None"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(str(item) for item in value) + "]"
    return str(value)


def _safe_float(value, default=None):
    """安全转换数值，失败时返回默认值。"""
    if value is None:
        return default
    try:
        number = float(value)
        if number != number:
            return default
        return number
    except Exception:
        return default

def _resolve_existing_path(path, candidate_dirs):
    """Resolve a relative path using likely project/result directories."""
    if not path:
        return path
    if os.path.isabs(path) and os.path.exists(path):
        return path
    if os.path.exists(path):
        return path
    normalized = str(path).replace("/", os.sep).replace("\\", os.sep)
    for base_dir in candidate_dirs:
        if not base_dir:
            continue
        candidate = os.path.abspath(os.path.join(base_dir, normalized))
        if os.path.exists(candidate):
            return candidate
    return path


def generate_abaqus_pullout_inp_template(
    fea_json_path,
    output_dir="result",
):
    """根据 FEA 前处理 JSON 生成 Abaqus inp 骨架模板。

    返回:
        成功时返回 inp 文件路径；失败时返回 None。
    """
    print("[ABAQUS-INP] start template generation")
    print("[ABAQUS-INP] source json:", fea_json_path)
    try:
        if not fea_json_path or not os.path.exists(fea_json_path):
            print("[ABAQUS-INP] template generation failed: source json not found")
            return None

        with open(fea_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        os.makedirs(output_dir, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(
            output_dir,
            "abaqus_pullout_template_{0}.inp".format(timestamp),
        )

        source_json_name = os.path.basename(fea_json_path)
        created_time = time.strftime("%Y-%m-%d %H:%M:%S")

        software_module = _safe_get(data, ["software_module"])
        analysis_type = _safe_get(data, ["analysis_type"])
        solver_target = _safe_get(data, ["solver_target"])
        screw_center = _safe_get(data, ["geometry", "screw_center"])
        screw_axis_vector = _safe_get(data, ["geometry", "screw_axis_vector"])
        screw_entry_point = _safe_get(data, ["geometry", "screw_entry_point"])
        screw_tip_point = _safe_get(data, ["geometry", "screw_tip_point"])
        pullout_load_direction = _safe_get(data, ["geometry", "pullout_load_direction"])
        mechanical_score = _safe_get(data, ["stability_results", "mechanical_score"])
        pullout_force_index = _safe_get(data, ["stability_results", "pullout_force_index"])
        estimated_pullout_force_n = _safe_get(data, ["stability_results", "estimated_pullout_force_n"])
        long_term_stability_score = _safe_get(data, ["stability_results", "long_term_stability_score"])
        long_term_loosening_risk = _safe_get(data, ["stability_results", "long_term_loosening_risk"])
        material_basis = _safe_get(data, ["material_basis", "material_basis"])
        screw_design_length = _safe_get(data, ["screw_design_parameters", "length_mm"])
        screw_top_diameter = _safe_get(data, ["screw_design_parameters", "top_diameter_mm"])
        screw_bottom_diameter = _safe_get(data, ["screw_design_parameters", "bottom_diameter_mm"])
        screw_mean_diameter = _safe_get(data, ["screw_design_parameters", "mean_diameter_mm"])
        thread_advance_parameter = _safe_get(data, ["screw_design_parameters", "thread_advance_parameter"])
        thread_width = _safe_get(data, ["screw_design_parameters", "thread_width_mm"])
        thread_subdivision = _safe_get(data, ["screw_design_parameters", "thread_subdivision"])
        bone_elastic_modulus = _safe_float(_safe_get(data, ["material_mapping", "elastic_modulus_mpa"]))
        bone_poisson_ratio = _safe_float(_safe_get(data, ["material_mapping", "poisson_ratio"]), default=0.3)
        material_mapping_method = _safe_get(data, ["material_mapping", "mapping_method"])
        density_formula = _safe_get(data, ["material_mapping", "density_formula"])
        elastic_modulus_formula = _safe_get(data, ["material_mapping", "elastic_modulus_formula"])
        mapping_reference = _safe_get(data, ["material_mapping", "mapping_reference"])
        calibration_warning = _safe_get(data, ["material_mapping", "calibration_warning"])
        bone_stl_path = _safe_get(data, ["geometry_files", "bone_stl_path"])
        screw_stl_path = _safe_get(data, ["geometry_files", "screw_stl_path"])
        geometry_export_status = _safe_get(data, ["geometry_files", "geometry_export_status"])
        volumetric_mesh_status = _safe_get(data, ["geometry_files", "volumetric_mesh_status"])
        mesh_generation_note = _safe_get(data, ["geometry_files", "mesh_generation_note"])
        bone_mesh_status = _safe_get(data, ["volume_mesh", "bone_mesh_status"])
        screw_mesh_status = _safe_get(data, ["volume_mesh", "screw_mesh_status"])
        overall_mesh_status = _safe_get(data, ["volume_mesh", "overall_mesh_status"])
        bone_mesh_path = _safe_get(data, ["geometry_files", "bone_mesh_path"])
        screw_mesh_path = _safe_get(data, ["geometry_files", "screw_mesh_path"])
        mesh_info_path = _safe_get(data, ["geometry_files", "mesh_info_path"])
        json_dir = os.path.dirname(os.path.abspath(fea_json_path))
        project_dir = os.path.dirname(json_dir)
        candidate_dirs = [os.getcwd(), project_dir, json_dir, os.path.abspath(output_dir)]
        bone_mesh_path = _resolve_existing_path(bone_mesh_path, candidate_dirs)
        screw_mesh_path = _resolve_existing_path(screw_mesh_path, candidate_dirs)
        mesh_info_path = _resolve_existing_path(mesh_info_path, candidate_dirs)
        node_number = _safe_get(data, ["volume_mesh", "node_number"])
        element_number = _safe_get(data, ["volume_mesh", "element_number"])
        mesh_assembly = _safe_get(data, ["mesh_assembly"], {})
        if build_abaqus_mesh_assembly is not None:
            mesh_assembly = build_abaqus_mesh_assembly(
                bone_mesh_path=bone_mesh_path,
                screw_mesh_path=screw_mesh_path,
                template_dir=output_dir,
            )
        mesh_include_block = _safe_get(mesh_assembly, ["include_block"], "** Mesh include block unavailable")
        mesh_assembly_status = _safe_get(mesh_assembly, ["status"])
        bone_include = _safe_get(mesh_assembly, ["bone_include"])
        screw_include = _safe_get(mesh_assembly, ["screw_include"])
        bone_part_path = _safe_get(mesh_assembly, ["bone_part_path"])
        screw_part_path = _safe_get(mesh_assembly, ["screw_part_path"])
        part_generation_status = _safe_get(mesh_assembly, ["part_generation_status"])
        bone_part_node_count = _safe_get(mesh_assembly, ["bone_part_node_count"])
        bone_part_c3d4_count = _safe_get(mesh_assembly, ["bone_part_c3d4_count"])
        screw_part_node_count = _safe_get(mesh_assembly, ["screw_part_node_count"])
        screw_part_c3d4_count = _safe_get(mesh_assembly, ["screw_part_c3d4_count"])
        bone_section_assigned = _safe_get(mesh_assembly, ["bone_section_assigned"])
        screw_section_assigned = _safe_get(mesh_assembly, ["screw_section_assigned"])
        abaqus_part_assembly_status = _safe_get(mesh_assembly, ["abaqus_part_assembly_status"])
        if bone_elastic_modulus is not None and bone_elastic_modulus > 0:
            bone_elastic_line = "{0:.6g}, {1:.6g}".format(bone_elastic_modulus, bone_poisson_ratio)
            bone_material_todo = "** HU-based estimated elastic modulus and Poisson ratio"
        else:
            bone_elastic_line = "1000., 0.3"
            bone_material_todo = "** TODO: Replace with CT-HU based elastic modulus and Poisson ratio"

        print("[ABAQUS-INP] bone elastic modulus from HU:", bone_elastic_modulus)
        print("[ABAQUS-INP] poisson ratio:", bone_poisson_ratio)
        print("[ABAQUS-INP] bone stl source:", bone_stl_path)
        print("[ABAQUS-INP] screw stl source:", screw_stl_path)
        print("[ABAQUS-INP] volume mesh status:", overall_mesh_status)
        print("[ABAQUS-MESH-ASSEMBLY] status:", mesh_assembly_status)

        template = """*Heading
** Pedicle screw axial pullout Abaqus inp skeleton template
** WARNING: This is a preprocessing template only. It is not a directly solvable FE model.
** Software module: {software_module}
** Created time: {created_time}
** Source JSON: {source_json_name}
** analysis_type: {analysis_type}
** solver_target: {solver_target}
** screw_center: {screw_center}
** screw_axis_vector: {screw_axis_vector}
** screw_entry_point: {screw_entry_point}
** screw_tip_point: {screw_tip_point}
** pullout_load_direction: {pullout_load_direction}
** material_basis: {material_basis}
** mechanical_score: {mechanical_score}
** pullout_force_index: {pullout_force_index}
** estimated_pullout_force_n: {estimated_pullout_force_n}
** long_term_stability_score: {long_term_stability_score}
** long_term_loosening_risk: {long_term_loosening_risk}
** Screw design length: {screw_design_length}
** Screw top diameter: {screw_top_diameter}
** Screw bottom diameter: {screw_bottom_diameter}
** Screw mean diameter: {screw_mean_diameter}
** Thread advance parameter: {thread_advance_parameter}
** Thread width: {thread_width}
** Thread subdivision: {thread_subdivision}
** Bone material mapping method: {material_mapping_method}
** Density formula: {density_formula}
** Elastic modulus formula: {elastic_modulus_formula}
** Mapping reference: {mapping_reference}
** Calibration warning: {calibration_warning}
** Bone STL source: {bone_stl_path}
** Screw STL source: {screw_stl_path}
** Geometry export status: {geometry_export_status}
** Volumetric mesh status: {volumetric_mesh_status}
** Mesh generation note: {mesh_generation_note}
** Bone mesh status: {bone_mesh_status}
** Screw mesh status: {screw_mesh_status}
** Overall mesh status: {overall_mesh_status}
** Bone mesh inp source: {bone_mesh_path}
** Screw mesh inp source: {screw_mesh_path}
** Mesh info json: {mesh_info_path}
** Mesh node number: {node_number}
** Mesh element number: {element_number}
** Mesh assembly status: {mesh_assembly_status}
** Part generation status: {part_generation_status}
** Bone mesh include enabled: {bone_include}
** Screw mesh include enabled: {screw_include}
** Bone part inp source: {bone_part_path}
** Screw part inp source: {screw_part_path}
** Bone Part node count: {bone_part_node_count}
** Bone Part C3D4 count: {bone_part_c3d4_count}
** Screw Part node count: {screw_part_node_count}
** Screw Part C3D4 count: {screw_part_c3d4_count}
** Bone Solid Section assigned: {bone_section_assigned}
** Screw Solid Section assigned: {screw_section_assigned}
** Abaqus Part assembly status: {abaqus_part_assembly_status}
**
** ----------------------------------------------------------------
** MATERIAL DEFINITIONS
** ----------------------------------------------------------------
*Material, name=Bone_CT_HU_Based
*Elastic
{bone_material_todo}
{bone_elastic_line}
**
*Material, name=Screw_Titanium
*Elastic
110000., 0.3
**
{mesh_include_block}
**
** ----------------------------------------------------------------
** ASSEMBLY
** ----------------------------------------------------------------
*Assembly, name=Assembly
*Instance, name=Bone-1, part=Bone
*End Instance
*Instance, name=Screw-1, part=Screw
*End Instance
** TODO: Define screw-bone contact interface
*End Assembly
**
** ----------------------------------------------------------------
** STEP: STATIC AXIAL PULLOUT
** ----------------------------------------------------------------
*Step, name=AxialPullout, nlgeom=YES
*Static
0.1, 1.0, 1e-05, 0.1
**
** TODO: Define boundary conditions
** TODO: Apply pullout load along screw axis vector
** Pullout direction vector: {screw_axis_vector}
** Estimated reference pullout force: {estimated_pullout_force_n} N
**
*Output, field
*Node Output
U, RF
*Element Output
S, E, SENER
*End Step
""".format(
            software_module=_format_value(software_module),
            created_time=_format_value(created_time),
            source_json_name=_format_value(source_json_name),
            analysis_type=_format_value(analysis_type),
            solver_target=_format_value(solver_target),
            screw_center=_format_vector(screw_center),
            screw_axis_vector=_format_vector(screw_axis_vector),
            screw_entry_point=_format_vector(screw_entry_point),
            screw_tip_point=_format_vector(screw_tip_point),
            pullout_load_direction=_format_value(pullout_load_direction),
            material_basis=_format_value(material_basis),
            mechanical_score=_format_value(mechanical_score),
            pullout_force_index=_format_value(pullout_force_index),
            estimated_pullout_force_n=_format_value(estimated_pullout_force_n),
            long_term_stability_score=_format_value(long_term_stability_score),
            long_term_loosening_risk=_format_value(long_term_loosening_risk),
            screw_design_length=_format_value(screw_design_length),
            screw_top_diameter=_format_value(screw_top_diameter),
            screw_bottom_diameter=_format_value(screw_bottom_diameter),
            screw_mean_diameter=_format_value(screw_mean_diameter),
            thread_advance_parameter=_format_value(thread_advance_parameter),
            thread_width=_format_value(thread_width),
            thread_subdivision=_format_value(thread_subdivision),
            material_mapping_method=_format_value(material_mapping_method),
            density_formula=_format_value(density_formula),
            elastic_modulus_formula=_format_value(elastic_modulus_formula),
            mapping_reference=_format_value(mapping_reference),
            calibration_warning=_format_value(calibration_warning),
            bone_stl_path=_format_value(bone_stl_path),
            screw_stl_path=_format_value(screw_stl_path),
            geometry_export_status=_format_value(geometry_export_status),
            volumetric_mesh_status=_format_value(volumetric_mesh_status),
            mesh_generation_note=_format_value(mesh_generation_note),
            bone_mesh_status=_format_value(bone_mesh_status),
            screw_mesh_status=_format_value(screw_mesh_status),
            overall_mesh_status=_format_value(overall_mesh_status),
            bone_mesh_path=_format_value(bone_mesh_path),
            screw_mesh_path=_format_value(screw_mesh_path),
            mesh_info_path=_format_value(mesh_info_path),
            node_number=_format_value(node_number),
            element_number=_format_value(element_number),
            mesh_assembly_status=_format_value(mesh_assembly_status),
            part_generation_status=_format_value(part_generation_status),
            bone_include=_format_value(bone_include),
            screw_include=_format_value(screw_include),
            bone_part_path=_format_value(bone_part_path),
            screw_part_path=_format_value(screw_part_path),
            bone_part_node_count=_format_value(bone_part_node_count),
            bone_part_c3d4_count=_format_value(bone_part_c3d4_count),
            screw_part_node_count=_format_value(screw_part_node_count),
            screw_part_c3d4_count=_format_value(screw_part_c3d4_count),
            bone_section_assigned=_format_value(bone_section_assigned),
            screw_section_assigned=_format_value(screw_section_assigned),
            abaqus_part_assembly_status=_format_value(abaqus_part_assembly_status),
            mesh_include_block=_format_value(mesh_include_block),
            bone_material_todo=_format_value(bone_material_todo),
            bone_elastic_line=_format_value(bone_elastic_line),
        )

        print("[ABAQUS-INP] output path:", output_path)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(template)
        print("[ABAQUS-INP] template generation done")
        return output_path
    except Exception as exc:
        print("[ABAQUS-INP] template generation failed:", exc)
        return None


if __name__ == "__main__":
    test_json = r"result/fea_preprocess_20260711_150752.json"
    if not os.path.exists(test_json):
        print("[ABAQUS-INP] template generation failed: test json not found:", test_json)
    else:
        generate_abaqus_pullout_inp_template(test_json)
