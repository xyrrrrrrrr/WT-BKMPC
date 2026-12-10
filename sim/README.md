# Archived WT-BKMPC Simulation Workflows

> **Version note:** This file documents archived experiment workflows. For current manuscript inputs and repository status, start at [`../README.md`](../README.md). The root TeX, bibliography, and referenced figure paths are present, but the TeX was updated after `WT_BKMPC.pdf`. The commands below run simulations and are included for researchers who want to reproduce archived experiment data.

定稿使用第四轮振子与机器人模型。持续噪声下的合法参考验证和图 2、图 4 精修使用以下独立入口，结果保存在 results/final_noise。原离线数据、三段式性能与消融数据按冻结哈希核验。

~~~powershell
cd sim
python -B -m bench1_2d.final_noise_run --workers 6 --trials 100
python -B -m bench1_2d.final_noise_plot
python -B bench1_2d/final_noise_verify.py
python -B -m bench1_2d.final_noise_report
~~~

以下保留第四轮原流程以便追溯。最终实验报告只包含论文采用的两个算例。

从项目根目录运行。第四轮复用归档离线模型和校准频数，在两个算例的三段式跟踪目标上各运行 100 条配对轨迹。生成独立核验、图 3、图 6 和报告。补跑前后均校验冻结结果及其余四幅图的 SHA-256。

```powershell
python -m pip install -r sim/requirements.txt
python -B sim/three_phase.py --workers 8
python -B sim/make_report.py
```

只对已归档结果重新独立核验、绘图及生成报告，可以运行 `python -B sim/make_report.py`。只运行独立校验时，从 `sim/` 运行 `python -B -m common.verify`。

用同一批初态和扰动复测两种管 MPC 的在线预算，可执行 `python -B sim/three_phase.py --compare-solver-budget --workers 4`，然后执行 `python -B sim/make_report.py --no-render` 更新性能表。

- [第四轮审稿级报告](experiment-report.md) 包含门禁核验、三段式性能和未达目标。
- [文件清单](results/file_manifest.csv) 包含项目相对路径、绝对路径、字节数和 SHA-256。
- [主性能数据](results/performance.csv) 包含全部 100 条配对轨迹的汇总。对应控制步、锥求解、控制输入、计划状态和实际闭环状态逐条存入相应 CSV。
- [固定计划传播](results/propagation_raw.csv) 保存 1000 条路径的所有扰动和误差。
- [单进程计时复测](results/serial_timing.csv) 与并行跑批的测量分列。包含原生锥求解时间、端到端 P95 和超过采样周期的百分比。
- [首轮性能摘要](results/round1_reference.json) 保留本轮整改前的性能结果。早期首轮走廊设置另见 [design_history.json](results/design_history.json)。

## 代码与论文的对应

| 路径 | 内容 |
|---|---|
| common/offline.py | Sections III–IV、附录 A–B。双线性 EDMD、独立校准、共同度量 SDP、风险表与区域库 |
| common/control.py | Section V、附录 C–D。严格移位、两种初始化半径、DPP SOCP、回溯验约及提前停止 |
| common/static_linear.py | 相同观测预算下的机器人定常巡航线性比较器 |
| common/experiments.py | 配对噪声、原始数据、闭环和扰动传播、统计计时 |
| common/verify.py | 逐区顶点矩阵、原子频数、半径和终端裕度复算，以及复现验收 |
| bench1_2d/system.py | 非线性振子、解析多项式残差与创新分布界 |
| bench1_2d/stress.py | 有界冲击及认证备份恢复 |
| bench2_unicycle/system.py | 正巡航移动坐标、三角调度、S 弯与完整终端证书的直线通过用例 |
| figures/plot_results.py | 从归档数值生成六组矢量 PDF 和 300 DPI PNG |

## 复现边界

主算例采用已知的有限非高斯扰动支撑。从相互独立的种子生成频数，按论文 Pinelis 和物理覆盖界计算半径。覆盖用每个原子自身作为代表点，物理量化距离恰为零。样本数为频数的真实总和。振子精确的条件均值和同步扰动耦合分别给出解析正则常数。机器人的航向包络包含逐网格段的解析余项。

两种机器人试验使用相同的正速度范围。窄走廊 S 弯通过全域 SDP 和小增益检查，按有限时域控制执行。低幅值直线参考另外满足完整终端包含，用于确认同一偏移输入域可以获得完整证书。状态和场景有各自的单位与初始分布。计时取本机实测值，重新运行时会受后台负载影响。
