# 五维轨迹联合搜索

`planning.trajectory_optimizer` 在离散网格上比较进针点、头尾角、内倾角、长度和外径。进针点用局部切平面的两个坐标表示。引擎不依赖界面，不改动旧的角度网格入口、进针点优化器或控制器。此版本用于研究联调，示例模型没有经过训练，不能据此估计实际患者风险或指导置钉。

## 在 Windows 复现体模验证

在项目根目录用配套的 Python 3.9、NumPy、SimpleITK、VTK 和 PyVista 运行。生成器与命令行要求输出目录尚不存在。只加载来源可信的本地 pickle，反序列化可以执行任意代码。

```powershell
.\py39.bat -m tests.optimizer_phantom --out result\fixture
.\py39.bat -m planning.trajectory_optimizer --pkl result\fixture\phantom.pkl --pose result\fixture\pose.json --diameters 3 3.5 --out result\joint
```

体模生成器使用项目已有的合成椎骨及其右侧轴线。PKL 保留原四项顺序（SimpleITK CT、骨网格、元数据、螺钉模板）。另用 schema_version=1 的 LPS 毫米位姿文件提供经验方案，加载时核验 CT 指纹。PKL 中的螺钉模板没有置入位姿。引擎沿用项目的圆柱几何检查，用距离经验入口最近的网格连通分量，在原 CT 的连续索引空间直接体素化。骨网格应封闭，且与 CT 共用物理坐标系。

默认读取 `lasso_model.example.json`，用 `--model` 指定训练后的同格式模型。可通过 `--params` 指定特征参数、`--age` 提供年龄、`--calibration` 指定可用于构造 LinearCalibration 的 JSON。BMD 模型不会退回使用 HU。调用方也可以复用已准备的解剖结构与模型。

```python
from planning.trajectory_optimizer import OptimizeConfig, optimize_trajectory

config = OptimizeConfig(lengths_mm=(40., 45., 50.), diameters_mm=(3., 3.5))
result = optimize_trajectory(anatomy, empirical_plan, risk_model, config, calib=None, age=None)
if result.optimized_plan is not None:
    print(result.status, result.risk_empirical, result.risk_optimized, result.comparison)
```

自定义解剖预处理参数时，传入相同的 `OptimizeConfig(params=...)`。结果中的 `empirical`、`grid_best` 和 `selected` 分别表示未经吸附的原始经验位姿、可评分的网格最优位姿与最终保留的方案。

## 搜索、计数和选择

1. 保留经验方案的几何状态、违例、质控、特征与风险。即使其几何不通过也尝试打分。若模型所需特征缺失，则记录错误，风险与相应降幅留空。
2. 按同侧 `width_inscribed_inner - 1.0` 预筛。默认长度为经验长度及上下各 5 mm，直径为 5.5 和 6.5 mm。缺失内径时没有合格档位。改变外径时不沿用原钉芯直径，F5 使用现有估算规则并记录质控。
3. 先沿经验轴找外到内的最近过零点，用骨有符号距离场梯度构造切面。两个切向坐标默认各取 ±2 mm、步长 1 mm，再沿法向二分吸附，要求绝对残差小于 0.0001 mm。没有有效交点或方向不入骨时淘汰。输出偏移为相对于原始入口的三维差向量及其欧氏长度。
4. 两角复用 `Rx(theta_x) @ Rz(-theta_y)`，方向为负第二列。默认粗搜各 ±5°，间隔 2.5°。对最优的三个不同入口与角度组合，分别固定该入口，以 1° 步长在局部 ±2° 内精搜并复试所有合格规格。始终限制在原 ±5°，跳过已计算组合。设 `refine_top_k=0` 关闭精搜。粗搜无可评分候选时不做精搜。结果仅保证已采样集合内的最小值。
5. 候选先做六项几何检查，只有 pass 才进入 CT 特征提取和风险计算。F4 复用预计算结果，F10 沿用同一年龄。几何通过但模型无法评分的候选不参与排名。风险相同时优先减少入口位移、角度变化、长度变化和直径变化。安全且可评分的经验方案若不劣于网格最优，则保留经验方案并返回 no_improvement。最终方案再次进行几何复核。
6. `optimization.json` 包含配置、尺寸、状态、计数、分项特征、选中方案的 comparison 及独立的 grid_comparison。绝对下降为经验概率减去目标概率，相对下降为绝对下降除以经验概率，分母为零时留空。负值表示风险上升。`comparison.csv` 并列显示三种方案及各阶段计数。

总数为粗搜和精搜去重后的规格组合数，不含另外计算的经验基线。总数等于尺寸淘汰数、投影淘汰数、几何淘汰数及安全通过数之和。indeterminate 已包含在几何淘汰数内，同一候选可以有多个违例，分项原因计数不可相加。没有可用网格解时返回 no_safe_candidate 或 no_scorable_candidate，仅在原方案安全且风险可用时保留它。无最终方案时仍写出报告，命令行退出码为 2。

## 体模记录

在本项目体模上，右侧最窄内径为 4.6997 mm。测试尺寸仅用于验证程序，未放宽几何阈值。

| 外径档位 (mm) | 总数 | 尺寸淘汰 | 投影淘汰 | 几何淘汰 | 安全通过并评分 |
|---|---:|---:|---:|---:|---:|
| 3.0、3.5 | 4182 | 0 | 0 | 2847 | 1335 |
| 3.5、5.5 | 4182 | 2091 | 0 | 1506 | 585 |
| 默认 5.5、6.5 | 3750 | 3750 | 0 | 0 | 0 |

两组合格档位实验得到同一体模解。按导出位姿在原始合成掩膜上独立重算，六项检查均通过，入口距离场值为 0。关节突仍以局部骨点集近似，不包含钉座；椎管距离使用现有代理结构。未验证真实患者的预测性能或临床安全性。
