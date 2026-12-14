# 轨迹优化界面与逐钉验证

本功能用于研究。示例权重未经训练，合成体模没有临床松动结局。图表和 p 值用于核对计算流程。模型同时参与候选选择和评分，预测值的下降不能证明实际松动率下降。

## 在规划界面中比较

1. 运行 `start.bat`，载入 CT、配准的椎骨网格和螺钉模板，在“智能规划”页底栏选择“智能轨迹优化…”。重新载入 CT 后也要重新绑定对应的骨网格。
2. 确认节段和患者侧别，按模型需要填写年龄。点击“读取当前螺钉”核对当前钉杆起点、方向和规格。也可以填入三维选点或直接输入 LPS 毫米坐标，以及头尾角 θx 和内倾角 θy，再点击“按上述入点与角度手动摆放”。输入按英文逗号分隔。未应用的手动输入不会用于评分。
3. 模板以局部 −Y 为钉尖方向提示。起点和终点来自钉杆拟合与网格轴向范围，实际模板含钉头时应核对包络和规格。手动摆放遵循 `Rx(θx) @ Rz(-θy)`。位姿读取使用当前完整变换，包含旋转和推进。
4. 默认使用 `script/planning/lasso_model.example.json`。BMD 需勾选开关，选择 `use_bmd=true` 模型和包含 `slope`、`intercept`、`source` 的线性标定 JSON。没有标定时不会自动转换。
5. 点击“智能轨迹优化”。后台使用离入点最近的连通骨表面、CT 参考网格和现有六项硬约束。三维中的半透明黄色表示原螺钉，绿色表示优化方案的参数化外径包络。切片只画当前层面与网格的交线，滚动可逐层查看。优化过程中变更病例、螺钉或位姿会使旧结果失效。
6. 点击“在结果页查看”核对详情。新方案通过硬约束才可应用，未训练模型仅允许在标有 synthetic 的体模上应用。应用会更新当前会话的控制器、规格、网格和复核位姿，保留原对象供“恢复经验方案”使用。切换病例或重置规划后原对比失效。不会改写原始 CT、模板、归档或历史复核记录。参数模型只显示外径圆柱，没有真实螺纹与钉座结构。

### 重现界面验收

在项目根目录执行。测试通过 Qt 的按钮和输入框驱动正式主窗口，用体模手动摆放控件录入已知位姿，结束后退出。测试只读取本地可信合成归档，缺少时由体模生成器创建。

~~~powershell
.\start.bat --verify-optimization
~~~

查看 `result/optimization_gui/gui.json`、`comparison.png`、`risk-card.png`。截图从四个 VTK 窗口读取实际像素，保留 Qt 控件。定时器记录仅表示主事件循环在搜索中仍有响应。

## 逐钉批量验证

~~~powershell
.\py39.bat verify_trajectory_optimization.py --demo --out '.\result\优化验证 3例'
~~~

这会生成三组同一解剖体模的变体，改变 CT 松质区 HU、侧别、经验角度和长度。体模使用 3 和 3.5 mm 测试档，安全阈值保持原值。每个体模一钉，标签留空。可复用生成的清单验证默认规格全部淘汰的情形。

~~~powershell
.\py39.bat verify_trajectory_optimization.py --manifest '.\result\优化验证 3例\synthetic_inputs\cases.csv' --diameters 5.5 6.5 --out '.\result\优化验证 无方案'
~~~

正式分析先按 [清单模板](step2_cases_template.csv) 和 [文件契约](step2_batch_export.md) 准备输入。每行一钉，以 `case_id` 标识同一患者，`screw_id` 在患者内唯一。路径相对于清单。使用术前 HU CT（MHA、NIfTI 或单帧 DICOM 序列）、同网格单椎 0/1 骨掩膜、可选椎体 ROI，以及绑定 CT 指纹的 LPS 位姿 JSON。已复核的真实置钉用 `actual`，可记录 `label` 为 0 或 1，未知留空。体模与非体模分批分析。

正式数据需显式指定研究方案中的概率阈值，选择对应模型文件。以下为从项目根目录运行的 PowerShell 模板。每次使用单独输出目录，以保留各次实验结果。

~~~powershell
$threshold = Read-Host '输入预先确定的高危概率阈值'
.\py39.bat verify_trajectory_optimization.py --manifest '.\study\cases.csv' --model '.\study\lasso_model.json' --threshold $threshold --out '.\result\study_run01'
~~~

默认长度为经验长度及其上下 5 mm，非体模默认直径 5.5、6.5 mm。可用 `--lengths` 和 `--diameters` 传入以空格分隔的档位。BMD 模型使用 `--calibration` 指定共用线性校准文件，或逐例提供完整的 `calib_muscle_hu`、`calib_fat_hu` 和 `calib_source`。缺失时逐行报错。共用标定文件优先。模型需要年龄时必须填写。姿态、指纹或掩膜不匹配时保留错误行，其他病例继续运行。出现错误行时退出码为 1。

## 结果与统计口径

| 文件 | 内容 |
| --- | --- |
| optimization_validation.csv | UTF-8 BOM，每个输入行保留一条记录。含标签、安全状态、违例、风险、绝对与相对变化、LPS 偏移、角度增量、规格、候选计数、耗时和失败原因 |
| optimization_summary.json | 逐钉描述统计、患者级配对检验、各项分子分母、搜索参数和模型、清单及规划代码指纹 |
| paired_risk.png | 每条线连接同一枚钉的经验与最终选用风险。仅包含双侧评分完整的记录 |

- `delta_p` 为经验概率减去最终选用概率，乘以 100 即百分点。相对降幅以经验概率为分母。负数保留，分母为零时留空。
- `new_plan` 为新推荐，`retained` 为保留通过检查的经验方案，`no_plan` 为未选出可用方案，`error` 为异常。保留经验方案时降幅为 0，网格候选风险与真实差值单列。无方案时不填补风险。
- 逐钉均值、中位数和高危降级率取完整配对。经验风险 ≥ 阈值且最终风险 < 阈值计为降级。另列未配对的基线高危数量。分母为 0 时比率为 null。
- 先对每位患者的完整配对差值取平均，再对患者均值等权进行双侧符号翻转置换检验。患者数 ≤ 18 时完全枚举，更多时使用固定种子 20261214 的 100000 次抽样及加一修正。该检验以患者间独立及零假设下差值符号可交换为前提。相同模型用于寻优和打分时，此结果仅作探索性描述。
- `hard_constraint_pass` 的分母为所有选用方案，含保留的经验方案。`new_plan_pass` 仅统计新推荐。`safe_output_coverage` 以全部输入行作分母。`without_output` 包括无方案和异常。
- `optimization_seconds` 从进入 `optimize_trajectory` 到返回，含经验评分和最终安全复检。平均耗时统计完成搜索的钉，包含无方案的搜索。共享的 CT 读取及解剖准备计入 `evaluation_seconds`。
