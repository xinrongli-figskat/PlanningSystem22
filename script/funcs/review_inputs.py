"""Local input snapshots bridging the Qt scene to planning.screw_review."""
from pathlib import Path
import os
import uuid

import numpy as np

from planning.batch_inputs import ID, read_ct, read_mask
from planning.coords import Volume
from planning.export_features import code_revision, digest, json_file
from planning.feature_pipeline import volume_fingerprint
from planning.image_io import write_mha
from planning.params import parameter_fingerprint
from planning.pose_recovery import shaft_estimate, transformed_endpoints
from planning.screw_review import read_json, sha

PROJECT = Path(__file__).resolve().parents[2]
REVIEW_ROOT = PROJECT / "result" / "ui_screw_reviews"
DECISIONS = {"accept": "接受位姿", "return": "退回调整", "insufficient": "证据不足"}
KINDS = {"candidate": "规划候选", "actual": "实际植入", "historical_estimate": "历史估计", "phantom": "体模"}


def proposed_geometry(controller):
    # OriginalModel is already translated to the viewer's local origin.
    fit = shaft_estimate(controller.OriginalModel, [0, -1, 0])
    points = transformed_endpoints([fit["entry"], fit["tip"]], controller.transform_matrix)
    return points, fit["section_diameter_mm"]


def storage_image(folder, image):
    key = volume_fingerprint(Volume.from_sitk(image))
    path = folder / (key + ".mha")
    if not path.exists():
        tmp = folder / (uuid.uuid4().hex + ".mha")
        try:
            write_mha(image, tmp)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    return key, path


def store_json(path, data):
    tmp = path.with_name(uuid.uuid4().hex + ".tmp")
    try:
        json_file(tmp, data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def scene_spec(root, image, values):
    inputs = root / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    bone = read_mask(Path(values["bone_mask"]), image)
    ct_key, ct = storage_image(inputs, image)
    bone_key, mask = storage_image(inputs, bone)
    identity = {k: values[k] for k in ("case_id", "screw_id", "level", "side")}
    identity.update(pose_kind="candidate", image_basis="preop_ct")
    start, tip = np.asarray(values["endpoints"], dtype=float)
    vector = tip - start
    length = float(np.linalg.norm(vector))
    if not np.isfinite(length) or length <= 0:
        raise ValueError("起点与钉尖必须是两个不同的有限坐标")
    pose = dict(identity, schema_version=1, coordinate_system="LPS_mm",
                reference_ct_fingerprint=ct_key, source="manual", entry_world=start.tolist(),
                axis=(vector/length).tolist(), length=length, outer_diameter=values["diameter"],
                inner_diameter=values.get("inner_diameter"))
    pose_path = inputs / (digest(pose) + ".json")
    store_json(pose_path, pose)
    spec = dict(identity, schema_version=1, operator=values["operator"], points_space="preop_patient_world",
                reference_ct_fingerprint=ct_key, ct_path=str(ct), bone_mask=str(mask),
                pose_file=str(pose_path), pose_input_sha256=sha(pose_path))
    if values.get("gui_placement"):
        spec["gui_placement"] = values["gui_placement"]
    return spec, {"mask": bone_key, "ct": ct_key, "pose": spec["pose_input_sha256"]}


def imported_spec(path):
    spec = read_json(path)
    if not isinstance(spec, dict) or spec.get("schema_version") != 1 or not spec.get("ct_path"):
        raise ValueError("请选择 2.4a 病例资料 case.json（含 CT、掩膜与位姿引用）")
    files = {}
    for key in ("ct_path", "bone_mask", "body_roi", "pose_file", "markups",
                "aligned_postop_ct", "registration_record"):
        if not spec.get(key):
            continue
        item = (path.parent / spec[key]).resolve()
        spec[key] = str(item)
        if key == "ct_path" and item.is_dir():
            ct, thickness = read_ct(item, spec.get("series_uid", ""))
            files[key] = [volume_fingerprint(Volume.from_sitk(ct)), thickness]
        else:
            files[key] = sha(item)
    return spec, files


def stage_request(root, *, imported=None, image=None, values=None):
    root = Path(root).resolve()
    spec, files = imported_spec(Path(imported).resolve()) if imported else scene_spec(root, image, values)
    if any(not ID.fullmatch(str(spec.get(k, ""))) for k in ("case_id", "screw_id", "operator")):
        raise ValueError("研究号、钉号及录入者均需使用字母开头的研究代号")
    key = digest([spec, files, parameter_fingerprint(), code_revision()])
    # Keep Windows paths short enough for the nested batch export staging files.
    work = root/"packages"/key[:24]
    work.mkdir(parents=True, exist_ok=True)
    binding = work/"request.sha256"
    try:
        with binding.open("x", encoding="ascii") as stream:
            stream.write(key)
    except FileExistsError:
        if binding.read_text(encoding="ascii") != key:
            raise ValueError("复核目录的完整输入指纹冲突，请重新提交")
    path = work/"case.json"
    store_json(path, spec)
    return path, work/"review"


def list_reviews(root):
    items = []
    for path in (Path(root)/"packages").glob("*/review/pending.json"):
        try:
            pending = read_json(path)
            package = path.parent
            end = package/"decision"/"decision.json"
            status = DECISIONS[read_json(end)["decision"]] if end.exists() else "待复核"
            ids = pending["identity"]
            label = "{} / {} · {} {} · {}".format(ids["case_id"], ids["screw_id"], ids["level"], ids["side"], status)
            items.append((end.stat().st_mtime if end.exists() else path.stat().st_mtime, label, package))
        except (OSError, KeyError, ValueError):
            continue
    return sorted(items, reverse=True)

