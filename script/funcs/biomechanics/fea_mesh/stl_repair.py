"""STL 表面模型修复预处理模块。

本模块用于 Gmsh 四面体体网格生成前的 STL 清理，尽量修复重复点、
重复面、法向混乱、小孔洞和非流形边等常见问题。
"""

from __future__ import annotations

import json
import math
import os


def _empty_repair_result(input_path, output_path):
    """返回默认修复结果。"""
    return {
        "input_path": input_path,
        "output_path": output_path,
        "original_points": None,
        "original_faces": None,
        "repaired_points": None,
        "repaired_faces": None,
        "non_manifold_edges": None,
        "boundary_edges": None,
        "boundary_edges_before": None,
        "boundary_edges_after": None,
        "self_intersection": None,
        "is_watertight": False,
        "watertight_status": False,
        "removed_faces": None,
        "repaired_status": "failed",
        "message": "",
    }


def _get_vtk():
    """导入 VTK，兼容 vtk 与 vtkmodules.all 两种环境。"""
    try:
        import vtk
        return vtk
    except Exception:
        import vtkmodules.all as vtk
        return vtk


def _count_feature_edges(vtk, polydata, boundary=True, non_manifold=False):
    """统计边界边或非流形边数量。"""
    try:
        edge_filter = vtk.vtkFeatureEdges()
        edge_filter.SetInputData(polydata)
        edge_filter.FeatureEdgesOff()
        edge_filter.ManifoldEdgesOff()
        edge_filter.BoundaryEdgesOn() if boundary else edge_filter.BoundaryEdgesOff()
        edge_filter.NonManifoldEdgesOn() if non_manifold else edge_filter.NonManifoldEdgesOff()
        edge_filter.Update()
        return int(edge_filter.GetOutput().GetNumberOfCells())
    except Exception:
        return None


def _extract_largest_component(vtk, polydata):
    """只保留最大连通壳，删除孤立组件和内部断开壳。"""
    connectivity = vtk.vtkPolyDataConnectivityFilter()
    connectivity.SetInputData(polydata)
    connectivity.SetExtractionModeToLargestRegion()
    connectivity.Update()
    return connectivity.GetOutput()


def _triangle_area(points):
    """计算三角形面积，用于删除退化三角形。"""
    ax, ay, az = points[0]
    bx, by, bz = points[1]
    cx, cy, cz = points[2]
    ab = (bx - ax, by - ay, bz - az)
    ac = (cx - ax, cy - ay, cz - az)
    cross = (
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    )
    return 0.5 * math.sqrt(cross[0] ** 2 + cross[1] ** 2 + cross[2] ** 2)


def _remove_duplicate_and_degenerate_triangles(vtk, polydata, area_eps=1e-10):
    """删除重复三角面和退化三角面。"""
    points = polydata.GetPoints()
    new_cells = vtk.vtkCellArray()
    seen = set()
    removed = 0

    for cell_id in range(polydata.GetNumberOfCells()):
        cell = polydata.GetCell(cell_id)
        if cell.GetNumberOfPoints() != 3:
            removed += 1
            continue

        ids = [int(cell.GetPointId(i)) for i in range(3)]
        if len(set(ids)) != 3:
            removed += 1
            continue

        key = tuple(sorted(ids))
        if key in seen:
            removed += 1
            continue
        seen.add(key)

        coords = [points.GetPoint(point_id) for point_id in ids]
        if _triangle_area(coords) <= area_eps:
            removed += 1
            continue

        triangle = vtk.vtkTriangle()
        for i, point_id in enumerate(ids):
            triangle.GetPointIds().SetId(i, point_id)
        new_cells.InsertNextCell(triangle)

    cleaned = vtk.vtkPolyData()
    cleaned.SetPoints(points)
    cleaned.SetPolys(new_cells)
    cleaned.Modified()
    return cleaned, removed


def _improve_triangle_quality(vtk, polydata):
    """轻量表面重整和质量改善，避免改变整体几何语义。"""
    smoother = vtk.vtkWindowedSincPolyDataFilter()
    smoother.SetInputData(polydata)
    smoother.SetNumberOfIterations(10)
    smoother.BoundarySmoothingOff()
    smoother.FeatureEdgeSmoothingOff()
    smoother.SetPassBand(0.1)
    smoother.NonManifoldSmoothingOn()
    smoother.NormalizeCoordinatesOn()
    smoother.Update()

    triangle = vtk.vtkTriangleFilter()
    triangle.SetInputConnection(smoother.GetOutputPort())
    triangle.Update()
    return triangle.GetOutput()


def _detect_self_intersection(vtk, polydata):
    """记录自交检测能力；VTK 基础环境下保守返回 unknown。"""
    # 完整三角面自交修复通常需要 MeshFix/CGAL 等专用库。
    # 当前阶段保留报告字段，避免给出不可靠的 false negative。
    return "unknown"


def _is_watertight_from_edges(boundary_edges, non_manifold_edges):
    """根据边界边和非流形边判断是否 watertight。"""
    return boundary_edges == 0 and non_manifold_edges == 0


def _repair_stl_file_with_pyvista(input_path, output_path, hole_size):
    """使用 PyVista 作为 STL 修复兜底路径。"""
    result = _empty_repair_result(input_path, output_path)
    try:
        import pyvista as pv

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        mesh = pv.read(input_path)
        result["original_points"] = int(getattr(mesh, "n_points", 0))
        result["original_faces"] = int(getattr(mesh, "n_cells", 0))

        repaired = mesh
        if hasattr(repaired, "clean"):
            repaired = repaired.clean(point_merging=True)
        if hasattr(repaired, "connectivity"):
            try:
                repaired = repaired.connectivity(largest=True)
            except TypeError:
                pass
        if hasattr(repaired, "triangulate"):
            repaired = repaired.triangulate()
        if hasattr(repaired, "fill_holes"):
            try:
                repaired = repaired.fill_holes(float(hole_size))
            except Exception:
                pass
        if hasattr(repaired, "compute_normals"):
            try:
                repaired = repaired.compute_normals(
                    consistent_normals=True,
                    auto_orient_normals=True,
                    splitting=False,
                    inplace=False,
                )
            except TypeError:
                repaired = repaired.compute_normals(inplace=False)
        if hasattr(repaired, "clean"):
            repaired = repaired.clean(point_merging=True)

        repaired.save(output_path)
        result["repaired_points"] = int(getattr(repaired, "n_points", 0))
        result["repaired_faces"] = int(getattr(repaired, "n_cells", 0))
        result["boundary_edges_before"] = None
        result["boundary_edges_after"] = None
        result["self_intersection"] = "unknown"
        result["is_watertight"] = bool(getattr(repaired, "is_manifold", False))
        result["watertight_status"] = result["is_watertight"]
        result["removed_faces"] = (
            result["original_faces"] - result["repaired_faces"]
            if result["original_faces"] is not None and result["repaired_faces"] is not None
            else None
        )
        result["repaired_status"] = "watertight" if os.path.exists(output_path) and result["is_watertight"] else "failed"
        result["message"] = "ok" if result["repaired_status"] == "watertight" else "repaired STL is not watertight"
        return result
    except Exception as exc:
        result["message"] = "PyVista repair failed: {0}".format(exc)
        return result


def repair_stl_file(
    input_path,
    output_path,
    hole_size=1000.0,
):
    """修复单个 STL 文件，并输出 repaired STL。

    处理流程:
        STLReader -> CleanPolyData -> TriangleFilter -> FillHolesFilter
        -> PolyDataNormals -> CleanPolyData -> STLWriter
    """
    print("[STL-REPAIR] start")
    result = _empty_repair_result(input_path, output_path)
    try:
        if not input_path or not os.path.exists(input_path):
            result["message"] = "input STL not found"
            print("[STL-REPAIR] original points:", result["original_points"])
            print("[STL-REPAIR] original faces:", result["original_faces"])
            print("[STL-REPAIR] watertight check")
            print("[STL-REPAIR] boundary edges:", result["boundary_edges_after"])
            print("[STL-REPAIR] self intersection:", result["self_intersection"])
            print("[STL-REPAIR] final status:", result["repaired_status"])
            print("[STL-REPAIR] output path:", result["output_path"])
            return result

        try:
            vtk = _get_vtk()
        except Exception:
            result = _repair_stl_file_with_pyvista(input_path, output_path, hole_size)
            print("[STL-REPAIR] original points:", result["original_points"])
            print("[STL-REPAIR] original faces:", result["original_faces"])
            print("[STL-REPAIR] watertight check")
            print("[STL-REPAIR] boundary edges:", result["boundary_edges_after"])
            print("[STL-REPAIR] self intersection:", result["self_intersection"])
            print("[STL-REPAIR] final status:", result["repaired_status"])
            print("[STL-REPAIR] output path:", result["output_path"])
            if result["repaired_status"] != "watertight":
                print("[STL-REPAIR] failed:", result["message"])
            return result

        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        reader = vtk.vtkSTLReader()
        reader.SetFileName(input_path)
        reader.Update()
        original = reader.GetOutput()
        result["original_points"] = int(original.GetNumberOfPoints())
        result["original_faces"] = int(original.GetNumberOfCells())
        result["boundary_edges_before"] = _count_feature_edges(
            vtk, original, boundary=True, non_manifold=False)

        clean_1 = vtk.vtkCleanPolyData()
        clean_1.SetInputData(original)
        clean_1.PointMergingOn()
        clean_1.Update()

        triangle = vtk.vtkTriangleFilter()
        triangle.SetInputConnection(clean_1.GetOutputPort())
        triangle.Update()

        largest = _extract_largest_component(vtk, triangle.GetOutput())
        deduped, removed_faces = _remove_duplicate_and_degenerate_triangles(vtk, largest)
        result["removed_faces"] = int(removed_faces)

        remeshed = _improve_triangle_quality(vtk, deduped)

        fill_holes = vtk.vtkFillHolesFilter()
        fill_holes.SetInputData(remeshed)
        fill_holes.SetHoleSize(float(hole_size))
        fill_holes.Update()

        normals = vtk.vtkPolyDataNormals()
        normals.SetInputConnection(fill_holes.GetOutputPort())
        normals.ConsistencyOn()
        normals.AutoOrientNormalsOn()
        normals.SplittingOff()
        normals.Update()

        clean_2 = vtk.vtkCleanPolyData()
        clean_2.SetInputConnection(normals.GetOutputPort())
        clean_2.PointMergingOn()
        clean_2.Update()
        repaired = clean_2.GetOutput()

        result["repaired_points"] = int(repaired.GetNumberOfPoints())
        result["repaired_faces"] = int(repaired.GetNumberOfCells())
        result["non_manifold_edges"] = _count_feature_edges(
            vtk, repaired, boundary=False, non_manifold=True)
        result["boundary_edges"] = _count_feature_edges(
            vtk, repaired, boundary=True, non_manifold=False)
        result["boundary_edges_after"] = result["boundary_edges"]
        result["self_intersection"] = _detect_self_intersection(vtk, repaired)
        result["is_watertight"] = _is_watertight_from_edges(
            result["boundary_edges"], result["non_manifold_edges"])
        result["watertight_status"] = result["is_watertight"]

        writer = vtk.vtkSTLWriter()
        writer.SetFileName(output_path)
        writer.SetInputData(repaired)
        writer.Write()

        if os.path.exists(output_path) and result["repaired_faces"] > 0 and result["is_watertight"]:
            result["repaired_status"] = "watertight"
            result["message"] = "ok"
        elif os.path.exists(output_path) and result["repaired_faces"] > 0:
            result["repaired_status"] = "failed"
            result["message"] = "repaired STL is not watertight"
        else:
            result["message"] = "writer did not create a valid STL"

        print("[STL-REPAIR] original points:", result["original_points"])
        print("[STL-REPAIR] original faces:", result["original_faces"])
        print("[STL-REPAIR] watertight check")
        print("[STL-REPAIR] boundary edges:", result["boundary_edges_after"])
        print("[STL-REPAIR] self intersection:", result["self_intersection"])
        print("[STL-REPAIR] final status:", result["repaired_status"])
        print("[STL-REPAIR] output path:", result["output_path"])
        return result
    except Exception as exc:
        result["message"] = str(exc)
        print("[STL-REPAIR] original points:", result["original_points"])
        print("[STL-REPAIR] original faces:", result["original_faces"])
        print("[STL-REPAIR] watertight check")
        print("[STL-REPAIR] boundary edges:", result["boundary_edges_after"])
        print("[STL-REPAIR] self intersection:", result["self_intersection"])
        print("[STL-REPAIR] final status:", result["repaired_status"])
        print("[STL-REPAIR] output path:", result["output_path"])
        print("[STL-REPAIR] failed:", exc)
        return result


def repair_fea_stl_files(
    bone_stl_path=None,
    screw_stl_path=None,
    output_dir=None,
):
    """修复骨模型和螺钉模型 STL，并返回修复结果。"""
    if output_dir is None:
        base_dir = os.path.dirname(os.path.dirname(bone_stl_path or screw_stl_path or "result/fea_geometry/x.stl"))
        output_dir = os.path.join(base_dir, "fea_geometry", "repaired")

    os.makedirs(output_dir, exist_ok=True)
    bone_output = os.path.join(output_dir, "bone_repaired.stl")
    screw_output = os.path.join(output_dir, "screw_repaired.stl")

    bone_result = repair_stl_file(bone_stl_path, bone_output)
    screw_result = repair_stl_file(screw_stl_path, screw_output)

    repair_summary = {
        "bone_repair": bone_result,
        "screw_repair": screw_result,
        "bone_repaired_stl_path": bone_output if bone_result.get("is_watertight") else None,
        "screw_repaired_stl_path": screw_output if screw_result.get("is_watertight") else None,
    }
    report_path = os.path.join(output_dir, "stl_repair_report.json")
    report = {
        "bone": {
            "original_faces": bone_result.get("original_faces"),
            "repaired_faces": bone_result.get("repaired_faces"),
            "removed_faces": bone_result.get("removed_faces"),
            "boundary_edges_before": bone_result.get("boundary_edges_before"),
            "boundary_edges_after": bone_result.get("boundary_edges_after"),
            "watertight_status": bone_result.get("is_watertight"),
            "self_intersection": bone_result.get("self_intersection"),
            "message": bone_result.get("message"),
        },
        "screw": {
            "original_faces": screw_result.get("original_faces"),
            "repaired_faces": screw_result.get("repaired_faces"),
            "removed_faces": screw_result.get("removed_faces"),
            "boundary_edges_before": screw_result.get("boundary_edges_before"),
            "boundary_edges_after": screw_result.get("boundary_edges_after"),
            "watertight_status": screw_result.get("is_watertight"),
            "self_intersection": screw_result.get("self_intersection"),
            "message": screw_result.get("message"),
        },
    }
    try:
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        repair_summary["repair_report_path"] = report_path
    except Exception as exc:
        repair_summary["repair_report_path"] = None
        repair_summary["repair_report_error"] = str(exc)
    return repair_summary
