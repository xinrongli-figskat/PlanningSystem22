"""螺钉有限元简化模型生成模块。

当真实螺纹 STL 拓扑过于复杂导致 Gmsh 无法体网格化时，本模块根据
螺钉点云估计主轴、长度和外径，生成一个闭合的简化圆柱 STL。
该简化模型用于有限元前处理兜底，不改变原始螺钉显示和生物力学评分。
"""

from __future__ import annotations

import os


def _empty_result(input_path, output_path):
    """返回默认简化结果。"""
    return {
        "input_path": input_path,
        "output_path": output_path,
        "status": "failed",
        "surface_count_before": None,
        "surface_count_after": None,
        "length_mm": None,
        "radius_mm": None,
        "axis": None,
        "message": "",
    }


def generate_screw_simplified_stl(
    input_stl_path,
    output_stl_path,
    segments=64,
):
    """根据 screw STL 的主轴、长度和外径生成简化闭合圆柱 STL。"""
    result = _empty_result(input_stl_path, output_stl_path)
    try:
        import numpy as np
        try:
            import vtk
        except Exception:
            import vtkmodules.all as vtk

        if not input_stl_path or not os.path.exists(input_stl_path):
            result["message"] = "input screw STL not found"
            return result

        reader = vtk.vtkSTLReader()
        reader.SetFileName(input_stl_path)
        reader.Update()
        polydata = reader.GetOutput()
        result["surface_count_before"] = int(polydata.GetNumberOfCells())

        vtk_points = polydata.GetPoints()
        if vtk_points is None or vtk_points.GetNumberOfPoints() < 3:
            result["message"] = "not enough screw STL points"
            return result

        points = np.array(
            [vtk_points.GetPoint(i) for i in range(vtk_points.GetNumberOfPoints())],
            dtype=float,
        )
        center = points.mean(axis=0)
        centered = points - center
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        axis = vh[0]
        axis_norm = np.linalg.norm(axis)
        if axis_norm <= 1e-8:
            result["message"] = "invalid screw axis"
            return result
        axis = axis / axis_norm

        projections = centered.dot(axis)
        min_proj = float(np.min(projections))
        max_proj = float(np.max(projections))
        length = max_proj - min_proj
        if length <= 1e-6:
            result["message"] = "invalid screw length"
            return result

        radial_vectors = centered - np.outer(projections, axis)
        radial_distances = np.linalg.norm(radial_vectors, axis=1)
        radius = float(np.percentile(radial_distances, 98.0))
        if radius <= 1e-6:
            radius = float(np.max(radial_distances))
        if radius <= 1e-6:
            result["message"] = "invalid screw radius"
            return result

        helper = np.array([1.0, 0.0, 0.0])
        if abs(float(np.dot(helper, axis))) > 0.9:
            helper = np.array([0.0, 1.0, 0.0])
        u = np.cross(axis, helper)
        u = u / np.linalg.norm(u)
        v = np.cross(axis, u)
        v = v / np.linalg.norm(v)

        p0 = center + min_proj * axis
        p1 = center + max_proj * axis

        out_points = vtk.vtkPoints()
        bottom_ids = []
        top_ids = []
        for i in range(int(segments)):
            theta = 2.0 * np.pi * i / float(segments)
            direction = np.cos(theta) * u + np.sin(theta) * v
            bottom = p0 + radius * direction
            top = p1 + radius * direction
            bottom_ids.append(out_points.InsertNextPoint(float(bottom[0]), float(bottom[1]), float(bottom[2])))
            top_ids.append(out_points.InsertNextPoint(float(top[0]), float(top[1]), float(top[2])))

        bottom_center_id = out_points.InsertNextPoint(float(p0[0]), float(p0[1]), float(p0[2]))
        top_center_id = out_points.InsertNextPoint(float(p1[0]), float(p1[1]), float(p1[2]))

        cells = vtk.vtkCellArray()

        def add_triangle(a, b, c):
            triangle = vtk.vtkTriangle()
            triangle.GetPointIds().SetId(0, int(a))
            triangle.GetPointIds().SetId(1, int(b))
            triangle.GetPointIds().SetId(2, int(c))
            cells.InsertNextCell(triangle)

        for i in range(int(segments)):
            j = (i + 1) % int(segments)
            add_triangle(bottom_ids[i], bottom_ids[j], top_ids[i])
            add_triangle(top_ids[i], bottom_ids[j], top_ids[j])
            add_triangle(bottom_center_id, bottom_ids[i], bottom_ids[j])
            add_triangle(top_center_id, top_ids[j], top_ids[i])

        simplified = vtk.vtkPolyData()
        simplified.SetPoints(out_points)
        simplified.SetPolys(cells)
        simplified.Modified()

        normals = vtk.vtkPolyDataNormals()
        normals.SetInputData(simplified)
        normals.ConsistencyOn()
        normals.AutoOrientNormalsOn()
        normals.SplittingOff()
        normals.Update()

        os.makedirs(os.path.dirname(output_stl_path), exist_ok=True)
        writer = vtk.vtkSTLWriter()
        writer.SetFileName(output_stl_path)
        writer.SetInputConnection(normals.GetOutputPort())
        writer.Write()

        result.update({
            "status": "generated" if os.path.exists(output_stl_path) else "failed",
            "surface_count_after": int(segments) * 4,
            "length_mm": float(length),
            "radius_mm": float(radius),
            "axis": [float(axis[0]), float(axis[1]), float(axis[2])],
            "message": "ok" if os.path.exists(output_stl_path) else "writer failed",
        })
        return result
    except Exception as exc:
        result["message"] = str(exc)
        return result
