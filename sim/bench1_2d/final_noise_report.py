"""Publish only the final fourth-round systems and continuous-noise upgrade."""

import json
from pathlib import Path

SIM=Path(__file__).resolve().parents[1]
DATA=SIM/"results/final_noise"


def load(name):
    return json.loads((DATA/name).read_text(encoding="utf8"))


def build():
    a,b=load("experiment_a_summary.json"),load("experiment_b_summary.json")
    verification=load("verification.json")
    qa=load("figure_qa.json")
    text=(SIM/"results/pendulum_preflight/previous_report.md").read_text(encoding="utf8")
    text=text.replace("# Tube-Based Bilinear Koopman MPC 第四轮数值实验报告",
                      "# Tube-Based Bilinear Koopman MPC 定稿数值实验报告",1)
    first=text.index("论文 SHA-256")
    text=text[:first]+(
        "采用第四轮两个最终算例、冻结离线认证库、三段式配对结果及消融结果。"
        "本轮新增合法参考下的持续噪声长时域实验 A 与 B，更新图 2、图 4。"
        "图 3 已恢复至第四轮原始字节哈希，图 6 和原有数值资产按冻结哈希核验。"
        "第四轮结果对应的论文 SHA-256 为 **6f6846eaa54c70ed440da68d00b3b2c1c6964533b327a86f978b688fb73a192f**。"
        "旧合成系统仍为最终 Benchmark 1，状态坐标为 p、q。"
        "\n\n"+text[first:]
    )
    lo=text.index("**边界扰动恢复。**")
    hi=text.index("**同预算求解复测。**",lo)
    intro=[
        "### Test 2 · 合法参考与持续 i.i.d. 噪声",
        "",
        "两组新实验均复用第四轮完整离线证书，参考输入为 0.2，参考位置约 0.2116。"
        "采用 Algorithm 1 的自由初始名义中心和半径、DPP 分支 SOCP、精确回代、代价守卫及认证移位备份。"
        "严格模式松弛固定为零，未使用软约束回退。B 的 k=0 直接执行第四轮已经精确核验的完整种子计划。",
        "",
        "A 为 100 条独立 64 步轨迹。初态与原工作域场景分布一致，扰动从原 11 原子尖峰长尾分布独立采样。"
        "B 沿用第四轮压力初态和种子输入，只有 k=0 被设置为正支撑端点。"
        "k≥1 继续用独立固定种子从同一原分布采样。"
        "分布包含一个零原子，因此部分随机采样自然为零。"
        "没有在注入后关闭噪声、筛选随机序列或按控制结果改写扰动。",
        "",
        "| 指标 | 实验 A | 实验 B | 理论对照 |",
        "|---|---:|---:|---|",
        f"| 轨迹数 × 步数 | {a['trials']} × {a['steps']} | {b['trials']} × {b['steps']} | 固定 T=64 |",
        f"| 完整计划后的移位检查数 | {a['shifted_trials']} | {b['shifted_trials']} | Thm. 2(1) |",
        f"| 移位直接完整可行率 | {a['shifted_full_pct']:.4g}% | {b['shifted_full_pct']:.4g}% | ≥96% |",
        f"| 完整起点 N 步窗口数 | {a['eligible_windows']} | {b['eligible_windows']} | Cor. 1(1) |",
        f"| 完整起点窗口联合安全率 | {a['full_start_joint_safe_pct']:.4g}% | {b['full_start_joint_safe_pct']:.4g}% | ≥80% |",
        f"| 全部窗口联合安全率 | {a['joint_safe_pct']:.4g}% | {b['joint_safe_pct']:.4g}% | 全窗口另列 |",
        f"| 硬输入违约率 | {a['input_violation_pct']:.4g}% | {b['input_violation_pct']:.4g}% | 0% |",
        f"| 完整可行率 | {a['full_pct']:.4g}% | {b['full_pct']:.4g}% | 与备份步另列 |",
        f"| 最大 J 增量 | {a['max_J_increase']:.4g} | {b['max_J_increase']:.4g} | ≤0 |",
        f"| 所有前缀式 (63) 最大超差 | {a['max_average_bound_excess']:.4g} | {b['max_average_bound_excess']:.4g} | ≤0 |",
        f"| 末16步 ℓ 最大值 | {a['tail_max']:.4g} | {b['tail_max']:.4g} | 界 {b['bound']:.4g} |",
        f"| 末16步 ℓ 均值 | {a['tail_mean']:.4g} | {b['tail_mean']:.4g} | 界 {b['bound']:.4g} |",
        f"| 尾段最大值 / 渐近界 | {a['tail_max_bound_ratio']:.4g} | {b['tail_max_bound_ratio']:.4g} | 有限尾段测量 |",
        f"| 尾段均值 / 渐近界 | {a['tail_mean_bound_ratio']:.4g} | {b['tail_mean_bound_ratio']:.4g} | 有限尾段测量 |",
        "",
        "Thm. 2(1) 的移位成功率分母为前一步执行完整计划的时刻。"
        "重叠闭环窗口按整条轨迹保留关联，不把所有窗口视为独立 Bernoulli 样本。"
        "B 的首次冲击是确定性支撑端点挑战，不能把其完整轨迹样本率用作 i.i.d. 概率估计。",
        "",
        f"**持续噪声备份恢复。** B 在 k={b['trigger']} 触发认证备份，"
        f"k={b['recovery']} 恢复完整可行，用时 {b['elapsed_steps']} 步，"
        f"满足 N−1={b['limit']} 的上界。首次实测误差、混合半径、支撑半径依次为 "
        f"{b['first_measured_error']:.5g}、{b['first_mixed_radius']:.5g}、{b['first_support_radius']:.5g}。"
        f"注入后 63 步有 {b['post_impulse_nonzero']} 次非零扰动。"
        "图 4 的局部放大框直接显示该次触发。"
        "名义 J 与实际阶段代价是不同量，持续噪声下尾段 ℓ 保留真实波动。",
        "",
        "| 实验 | trial | 备份触发 k | 恢复 k | 恢复步数 |",
        "|---|---:|---:|---:|---:|",
    ]
    for label,summary in (("A",a),("B",b)):
        for event in summary["backup_episodes"]:
            intro.append(f"| {label} | {event['trial']} | {event['trigger']} | {event['recovery']} | {event['steps']} |")
    if not a["backup_episodes"]:
        intro.append("| A | 全部 | 未观察到 | N/A | N/A |")
    intro += [
        "",
        f"随机种子为 A={a['seed_metadata'][0]['seed']}、B={b['seed_metadata'][0]['seed']}，"
        "每条轨迹的派生种子、初态、计划和扰动逐步归档。"
        "有限尾段满足式 (64) 数值上界是与理论一致的证据，不能从有限样本推断无限时域 limsup。",
        "",
        "| 新实验在线计时 | 单步原生求解总时间均值 ms | 决策均值 / P95 ms | 平均 SCP 次数 |",
        "|---|---:|---:|---:|",
        f"| A，{a.get('workers', '多进程')} | {a['solver_avg']:.4g} | {a['decision_avg']:.4g} / {a['decision_p95']:.4g} | {a['avg_iters']:.4g} |",
        f"| B，单进程 | {b['solver_avg']:.4g} | {b['decision_avg']:.4g} / {b['decision_p95']:.4g} | {b['avg_iters']:.4g} |",
        "",
        "[A 逐步轨迹](results/final_noise/experiment_a.csv) · "
        "[A 汇总与种子](results/final_noise/experiment_a_summary.json) · "
        "[B 逐步轨迹](results/final_noise/experiment_b.csv) · "
        "[B 汇总与种子](results/final_noise/experiment_b_summary.json)",
        "",
    ]
    text=text[:lo]+"\n".join(intro)+text[hi:]
    text=text.replace("仍由冻结压力用例核验", "由本轮持续噪声 A/B 核验")
    text=text.replace("每方法 100 条，压力试验恢复 2 步", "每方法 100 条，持续噪声压力试验恢复 2 步")
    stop=text.find("### 全部文件路径")
    if stop>=0:
        text=text[:stop]
    text += (
        "\n## 8. 定稿复算与绘图升级\n\n"
        "独立核验复算原有两算例离线证书、1000 次覆盖、冻结闭环与消融、两档求解预算及新 A/B 的逐步计划。"
        "原历史冻结检查中仅图 2、图 4 是本轮允许更新项，原清单保留。"
        "图 3、图 6 按第四轮历史哈希额外核对。新数据一致性与定理验收在核验 JSON 中分别报告。\n\n"
        "图 2 复用原 1000 条滚动数据，第 1 步三个越界样本用红叉高亮，其中两个相同数值的叉号仅在水平方向错开。"
        "图 4 使用持续噪声 B，保留触发放大框、备份区间和真实尾段阶段代价。\n\n"
        "[最终独立核验](results/final_noise/verification.json) · "
        "[恢复核对](results/final_noise/restoration.json) · "
        "[图表 QA](results/final_noise/figure_qa.json)\n\n"
        "~~~powershell\ncd sim\n"
        "python -B -m bench1_2d.final_noise_run --workers 6 --trials 100\n"
        "python -B -m bench1_2d.final_noise_plot\n"
        "python -B bench1_2d/final_noise_verify.py\n"
        "python -B -m bench1_2d.final_noise_report\n~~~\n"
    )
    text=text.replace("第四轮正式补跑、制图与核验合计 **456 s**。", "第四轮原始补跑、制图与核验合计 **456 s**。")
    text=text.replace("论文 Proposition 4 对同一可容许参考的代价下降与跟踪界仍由冻结压力用例核验。",
                      "论文 Proposition 4 对同一可容许参考的代价下降与跟踪界由本轮持续噪声 A/B 核验。")
    assert "Duffing" not in text and "倒立摆" not in text
    (SIM/"experiment-report.md").write_text(text,encoding="utf8")


if __name__=="__main__":
    build()
