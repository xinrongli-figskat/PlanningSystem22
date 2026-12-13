"""Stable feature export schema. The same descriptions ship with each batch."""
from .feature_pipeline import FEATURE_COLUMNS

COLUMNS = {
    "case_id": "清单研究编号，训练和测试按此分组",
    "screw_id": "病例内钉或方案编号，与 case_id 构成行主键",
    "level": "清单节段，历史估计可为 UNKNOWN", "side": "患者侧别 L 左 R 右",
    "pose_kind": "actual 已确认实际钉道；candidate 规划候选；phantom 体模；historical_estimate 历史估计",
    "image_basis": "输入位姿的影像依据", "pose_source": "位姿文件的来源分类",
}
COLUMNS.update(zip(FEATURE_COLUMNS, (
    "入口区平均 HU", "椎弓根与椎体交界区平均 HU", "螺钉末段区域平均 HU",
    "椎体松质骨区域平均 HU", "骨内螺纹壳平均 HU", "沿钉分段 HU 均值的变异系数，SD/均值",
    "轴线上全部骨内区间总长，mm", "螺钉外径 / 峡部宽度", "钉轴与椎弓根轴夹角，度",
    "清单提供的年龄，岁，缺省留空")))
COLUMNS.update({
    "t_in_mm": "首次入骨轴向位置，mm", "t_pb_mm": "椎弓根与椎体交界轴向位置，mm",
    "f7_first_contiguous_mm": "首个连续骨内区间长度，mm", "axis_exit": "轴线到钉尖之前是否出骨",
    "axis_reentry": "轴线是否出骨后再入骨", "f6_sd_hu": "有效分段均值的总体标准差，HU",
    "f6_mean_hu": "有效分段均值的平均，HU", "f6_n_segments": "有效分段数",
    "f5_coverage": "f5_valid_coverage 的兼容列", "f5_bone_coverage": "螺纹壳骨内体积分数",
    "f5_valid_coverage": "螺纹壳中骨内且 HU 有效的体积分数",
    "f4_source": "F4 区域来源", "f4_volume_mm3": "F4 区域总体积，mm³",
    "cortical_margin_mm": "F4 皮质剔除参数，mm",
    "geometry_status": "pass 满足当前几何判据，flagged 触发阈值，indeterminate 信息不足",
    "wall_min_clearance_mm": "忽略入口豁免区后的骨壁最小余量，mm，负值表示越界",
    "canal_min_distance_mm": "螺钉表面到椎管的最小有符号距离，mm",
    "tip_probe_phi_mm": "钉尖沿钉轴再前进 safety.tip_margin 处的骨有符号距离，mm，骨内为负",
    "pedicle_status": "本侧定位状态", "pedicle_exit_reason": "本侧定位退出原因",
    "pedicle_iterations": "本侧定位迭代次数", "junction_left": "左侧椎体交界状态",
    "junction_right": "右侧椎体交界状态", "qc_flags": "分号分隔的原始特征和质控原因",
    "missing_reasons": "JSON 对象，按缺失特征列出程序记录的原因；no_specific_reason_reported 表示未记录具体原因",
    "missing_features": "缺失的 F1–F10 列，结合本侧退出原因、交界状态与 qc_flags 解读",
})
for i in range(1, 6):
    COLUMNS["f%d_n" % i] = "F%d 有效体素/样点数，F5 统计骨内样点" % i
    COLUMNS["f%d_valid_volume_mm3" % i] = "F%d 有效采样体积，mm³" % i
for name in FEATURE_COLUMNS[:5]:
    COLUMNS[name[:-3] + "_bmd"] = name + " 经显式两点研究标定的值，mg/ml"
COLUMNS["f6_sd_bmd"] = "分段标准差经研究标定的值，mg/ml"
for xyz in "xyz":
    COLUMNS["spacing_%s_mm" % xyz] = xyz + " 网格间距，mm"
COLUMNS.update({
    "slice_thickness_mm": "DICOM 一致的原始层厚，mm，未知留空",
    "sex": "清单性别 M/F/U", "fused_levels": "清单固定节段数",
    "is_end_vertebra": "清单是否端椎 0/1", "followup_months": "清单随访时间，月",
    "label": "随访松动标签，0 阴性 1 阳性，未知留空；仅已确认实际钉道可关联",
    "calibration_status": "applied 已标定，missing 缺失，incomplete 不完整，invalid 无效",
    "calibration_fingerprint": "标定内容与来源摘要", "feature_version": "特征定义版本",
    "params_fingerprint": "计算参数摘要", "code_fingerprint": "计算源码摘要",
    "ct_fingerprint": "原 CT 体素数据类型、内容与几何摘要",
    "mask_fingerprint": "输入整椎掩膜内容与几何摘要", "roi_fingerprint": "可选 F4 范围摘要",
    "pose_fingerprint": "钉道身份、来源及几何规格摘要",
})

