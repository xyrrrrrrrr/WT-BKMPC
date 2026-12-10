"""Generate the Chinese audit report, vector figures and complete path manifest."""

import argparse
import hashlib
import time
import numpy as np

from common.experiments import ROOT, OUT, save, table
from common.verify import verify
from figures.plot_results import LABELS, three_phase_figures, meta, read


def number(value):
    if value is None or value == "":
        return "—"
    try:
        return f"{float(value):.4g}"
    except (ValueError,TypeError):
        return str(value)


def fmt(value):
    if isinstance(value,(list,tuple,np.ndarray)):
        return "["+", ".join(fmt(y) for y in value)+"]"
    return number(value)


def build(render=True):
    start=time.perf_counter()
    figures=three_phase_figures() if render else meta("figure_qa.json")["figures"]
    checked=verify()
    audit=[meta(n+"_audit.json") for n in ("oscillator","unicycle","unicycle_straight_certificate")]
    a,b,c=audit
    env=meta("environment.json")
    design=meta("design_parameters.json")
    coverage=meta("coverage.json")
    stress=meta("stress_summary.json")
    perf={r["name"]:r for r in read("performance.csv")}
    sweep=read("sensitivity.csv")
    proposed,uniform=[perf["oscillator_"+m] for m in ("proposed","uniform")]
    current={r["name"]:r for r in read("round4_performance.csv")}
    names={**LABELS,"nominal":"Nominal BKMPC","robust":"SafEDMD-Tube (Robust)","linear":"Linear Mixed-Tube"}
    execution=meta("round4_execution.json")
    offline=checked["offline"]
    cases=[offline[key] for key in ("oscillator","unicycle","straight")]
    test=checked["targets"]
    output=[]

    def para(t=""):
        output.extend([t,""])

    def heading(t):
        para("## "+t)

    def grid(headers,rows):
        output.append("| "+" | ".join(headers)+" |")
        output.append("|"+"|".join("---" for _ in headers)+"|")
        output.extend("| "+" | ".join(str(x) for x in line)+" |" for line in rows)
        output.append("")

    def flag(key):
        return "PASS" if test[key] else "FAIL"

    def fields(keys):
        return [fmt([r[k] for k in keys]) for r in audit]

    def pair(r,*keys):
        return " / ".join(fmt(r[k]) for k in keys)

    para("# Tube-Based Bilinear Koopman MPC 第四轮数值实验报告")
    heading("1. Execution Summary")
    para(f"论文 SHA-256 为 **{env['tex_sha256']}**。使用 {env['cpu']}，{env['threads']} 个逻辑线程，Python {env['python'].split()[0]}。第四轮闭环执行使用 {execution['workers']} 个工作进程和单线程数值库。依赖为 "+", ".join(f"{k} {v}" for k,v in env["packages"].items())+"。CLARABEL 用于 SDP 和带 DPP 缓存的 SOCP。")
    grid(["首轮理论和复现门禁","结果","证据"],[
         ["Gate 1 · 主算例完整离线证书",checked["gates"]["Gate 1"],"秩、校准事件、顶点 SDP、筛查、参考等式、三个终端包含"],
         ["Gate 2 · 固定计划收紧与覆盖",checked["gates"]["Gate 2"],f"{checked['successes']}/{coverage['paths']} 条联合覆盖，目标 {fmt(100*(1-a['alpha']))}%"],
         ["Gate 3 · 配对闭环与认证备份",checked["gates"]["Gate 3"],f"每方法 {env['trials']} 条，压力试验恢复 {fmt(stress['elapsed_steps'])} 步"],
         ["Gate 4 · 统一外包与风险／样本扫描",checked["gates"]["Gate 4"],"传播半径、四档风险和全部配对代价"]])
    status=checked["round4"]["cases"]
    objectives=[]
    for case,label,threshold in (("oscillator","振子",95),("unicycle","Unicycle",90)):
        wt,rob,lin,nom=[current[f"round4_{case}_{m}"] for m in ("proposed","robust","linear","nominal")]
        comparisons=[
            ("proposed",f"WT 完整可行 ≥{threshold}%，联合违规 ≤5%，硬输入违规为零",pair(wt,"full_pct","joint_pct","input_pct")),
            ("nominal","Nominal 联合违规 ≥20%",fmt(nom["joint_pct"])),
            ("robust","SafEDMD-Tube 阶段代价和 RMSE 高于 WT",pair(rob,"stage","rmse")+" vs "+pair(wt,"stage","rmse")),
            ("linear","Linear 表现分离及劣势",pair(lin,"full_pct","joint_pct","stage","rmse"))]
        objectives.extend([label+" · "+description,"PASS" if status[case][key] else "FAIL",values]
                          for key,description,values in comparisons)
    grid(["三段式闭环验收","状态","实测"],objectives)
    para("每个方法执行同一组 100 条配对轨迹。联合违规率按全部重叠预测窗口统计。振子 Linear 的验收条件为可行率、代价或违规率至少一项劣于 WT。机器人 Linear 的全面劣势同时检查完整可行率、联合违规率、阶段代价与 RMSE。")
    heading("2. Benchmark 1 & 2 Exact Parameter Table")
    d=design["oscillator"]
    f=d["F_linear"]
    g=d["G_constant"]
    dg=d["G_state"]
    para(rf"振子工作坐标满足 $p^+={f[0][0]:g}p+{f[0][1]:g}q+{d['cubic']:g}q^3+({g[0]:g}+{dg[0]:g}q)u+w_o$，$q^+={f[1][1]:g}q+{a['noise_direction'][1]:g}w_o$。取 $C^2$ 多项式提升 $\Phi=(1,p,q,b_2q^2,b_3q^3,b_4q^4,b_\times pq)^\top$，其中四个系数是 {fmt(d['dictionary'])}。名义参考选取输入 {fmt(d['reference_input'])} 的已辨识双线性固定点。标称位置和速度以外的物理区域均通过工作域上顶点检查。")
    para(f"采用方案 1A 的有限字典多项式结构。Euler 向量场中的状态三次项系数为 {fmt(d['cubic']/a['dt'])}，状态与输入耦合系数为 {fmt(d['G_state'][0]/a['dt'])}。使用三次恢复项及带噪声耦合的状态分量。")
    robot=design["unicycle"]
    para(rf"机器人采用 $\xi=s_x(x-k\Delta t\,v_c)$、$u_1=v-v_c$、$u_2=\omega$，其中 $v_c={b['cruise']:g}$。精确更新为 $\xi^+=\xi+s_x\Delta t[(v_c+u_1)\cos\theta-v_c]$，$y^+=y+\Delta t(v_c+u_1)\sin\theta+w_o$，$\theta^+=\theta+\Delta t\,u_2$。身份提升 $\Phi=(1,\xi,y,\theta)^\top$。实际速度始终在 {fmt(robot['physical_speed'])}。两组第四轮参考都在第 7.5 和 15.5 步经过上墙，采用保形三次样条插值。直线认证用例求同一速度域内的代理模型低幅值精确固定点。")
    pairs=[
         ("采样时间 (s)",("dt",)),("物理 / 输入 / 简约提升维数",("n","m","h")),
         ("每个辨识点与输入的样本量",("Nid","M")),
         ("每个校准锚点对的样本量",("Ncal","Mcal")),
         ("区域数 / 输入锚点 / 时域",("nZ","J","N")),("风险 α / η / β",("alpha","eta","beta")),
         ("Q / R / QN 对角线",("Q","R","QN")),("Pmax / Bmax / 风险表网格",("Pmax","Bmax","grid_T")),
         ("校准和约束坐标的纵向尺度",("longitudinal_scale",))]
    body=[[label,*[pair(q,*keys) for q in audit]] for label,keys in pairs]
    body.extend([
        ["每条实际轨迹步数",execution["cases"]["oscillator"]["steps"],execution["cases"]["unicycle"]["steps"],c["steps"]],
        ["状态盒下界",*[fmt(-np.asarray(q["state_b"][q["n"]:])) for q in audit]],
        ["状态盒上界",*[fmt(q["state_b"][:q["n"]]) for q in audit]],
        ["工作域下界 / 上界",*[fmt(q["library"]) for q in audit]],
        ["输入下界 / 上界",*[fmt(q["U"]) for q in audit]],
        ["物理扰动方向 / 标量端点",*[fmt(q["noise_direction"])+" / "+fmt(max(q["noise_atoms"])) for q in audit]],
    ])
    grid(["设置","振子","机器人 S 弯","机器人直线证书"],body)
    para("扰动均取已知一维离散紧支撑。中心尖峰和长尾各自的点质量、所有辨识点、输入锚点、区域盒和参考样本均在审计 JSON。用多项分布频数精确表示每批独立分类采样。最终验收种子与候选设计的试跑分开，完整配对随机序列以及随机种子已保存。[振子审计](results/oscillator_audit.json) · [S 弯审计](results/unicycle_audit.json) · [直线审计](results/unicycle_straight_certificate_audit.json)")
    heading("3. Offline Certification Audit")
    reg=[("Lphi",r"$L_\Phi$"),("LDphi",r"$L_{D\Phi}$"),("Lfx",r"$L_f^x$"),("Lfu",r"$L_f^u$"),
         ("Hdu",r"$H_d^u$"),("sigmax",r"$\sigma_{\rm id}^x$"),("sigmau",r"$\sigma_{\rm id}^u$"),
         ("Ldx",r"$L_d^x$"),("Ldu",r"$L_d^u$"),("Lwx",r"$L_w^x$"),("Lwu",r"$L_w^u$")]
    grid(["先验或导出量","振子","机器人 S 弯","机器人直线证书"],
         [[label,*[fmt(cfg["reg"][key]) for cfg in audit]] for key,label in reg])
    generic=a["reg"]
    para(rf"振子对真实条件均值和代理之差建立多项式系数绝对值包络。由于 $q^+$ 与 $u$ 无关，所有提升分量的条件均值对 $u$ 仿射，故 $H_d^u=0$。令 $\nu$ 为标量扰动方向的第二分量，乘积提升的中心化创新含 $(\nu f_p+f_q)w_o$，因此状态与控制均改变其分布。用共享扰动耦合展开 $w_o$、$w_o^2-\mathbb E w_o^2$、$w_o^3$ 三项，逐项以解析导数界和绝对矩上界约束 $W_1$。附录 A 的通用充分界仍可计算，其中 $H_d^u={fmt(generic['generic_Hdu'])}$、$L_w^x={fmt(generic['generic_Lwx'])}$、$L_w^u={fmt(generic['generic_Lwu'])}$。直接代入通用常数会使本设计的终端或概率收紧失效。采用的是 Assumption 3 允许的解析界。")
    para("机器人对航向作确定性网格包络，并在每段加入解析 Lipschitz 余项。纵向和横向上的残差导数依赖通过盒顶点覆盖。原状态下的条件均值关于偏移输入仿射，且身份提升使中心化创新恒等于加性扰动，因此三个相关常数为零。两种机器人用例均在输入矩形的两个三角形上按重心坐标调度。")
    para(r"Pinelis 半径为 $\epsilon^d=s_\Xi\sqrt{2\log(2/\beta^d)/M_{\rm cal}}$。本文使用的物理扰动支撑由已公告的原子组成。以每个物理原子作为自己的代表点，量化费用 $2L_\Phi\tau_w$ 恰为零，经验格点质量的统计项仍按附录 A 计算。$\zeta$ 使用 $2^L-2$ 的有限覆盖界，$\epsilon^w=\epsilon^d+\zeta$。所有区域增量、反馈修正、CVaR、截断和时间传播保持论文公式。")
    body=[
        ["rank(X) / cond(X)",*[pair(v,"rank","condition") for v in cases]],
        ["SDP 求解状态 / 顶点收缩块",*[pair(q["lmi"],"status","vertex_blocks") for q in audit]],
        ["重算收缩块 / 增益块 / X-I 的最小特征值",*[pair(v,"min_contraction_eigenvalue","min_gain_eigenvalue","min_X_eigenvalue") for v in cases]],
        [r"$\rho,\bar\kappa,\rho_{\rm eff}$",*fields(("rho","kappa_bound","rho_eff"))],
        ["单锚点筛查",*[fmt(v["screening"]) for v in cases]],
        [r"锚点 $\epsilon^d,\zeta,\epsilon^w$",*[pair(q["cal"],"ed","zeta","ew") for q in audit]],
        [r"物理覆盖 $L,\tau_w$ 与每项 $\beta_{p,a}$",*[pair(q["cal"],"L","tau_w","beta_anchor") for q in audit]],
        ["真实均值误差 / W1 有序耦合上界",*[pair(v,"actual_mean_error","actual_W1_coupling") for v in cases]],
        [r"$\bar d_{\max},\bar w,\bar\tau_\infty$",*fields(("dmax","wbar","tau_inf"))],
        [r"$r_f,\gamma_f$ 的证书候选",*fields(("rf","gamma"))],
        ["参考等式最大残差",*[fmt(v["reference_defect"]) for v in cases]],
        ["终端区域 / 状态 / 输入最小裕度",*[
         pair(v["recomputed_terminal_margins"],"region","state","input") if v["recomputed_terminal_margins"] else "—" for v in cases]],
        ["完整终端证书",*["PASS" if v["terminal_certified"] else "FAIL" for v in cases]],
        ["重算半径、中心、CVaR 表的最大差",*[fmt(v["formula_max_discrepancy"]) for v in cases]],
    ]
    grid(["检查项","振子","机器人 S 弯","机器人直线证书"],body)
    para("振子在 $X=P^{-1}=I$ 上综合区域增益；机器人 SDP 联合求解自由公共度量 $X$ 和多区域增益。求解阶段给收缩与增益约束预留微小数值裕度，存档中按报告的外层谱界重验。直线巡航用例的 SDP 求解器即使返回近似状态，所有证书矩阵也以存档变量独立重验。")
    heading("4. Uncertainty Propagation & Coverage Results")
    tubes=coverage["all_steps"]
    ratio=np.array([row["ratio"] for row in tubes])
    para(f"固定全可行计划的原始创新半径／支撑界均值、最小值和最大值为 {fmt([ratio.mean(),ratio.min(),ratio.max()])}。平均收紧 **{fmt(checked['strict_shrink_percent'])}%**。终端混合管／支撑管为 {fmt(tubes[-1]['tau']/tubes[-1]['support'])}。加入全部 1000 条独立真实系统滚动轨迹后，联合覆盖 **{fmt(100*coverage['joint'])}%**，双侧 95% Clopper–Pearson 区间为 {fmt(100*np.array(checked['clopper_pearson95']))}%。独立脚本检查各步半径次序、实际误差支撑覆盖和候选精确可行性。")
    grid(["预测步","名义输入","混合半径","支撑半径","实测单步覆盖 %","实测最大误差"],
         [[q["step"],fmt(q["u"]),fmt(q["tau"]),fmt(q["support"]),fmt(100*q["coverage"]),fmt(q["max_error"])]
          for q in tubes])
    para("[固定输入五步扫描](results/round3_input_curves.csv) · [传播半径](results/propagation.csv) · [1000 条轨迹原始数据](results/propagation_raw.csv)")
    input_scan=read("round3_input_curves.csv")
    for field,label in (("proposed_a","首步收缩率"),("proposed_tauN","五步混合管半径"),("proposed_risk","首步创新半径")):
        values=np.array([float(r[field]) for r in input_scan])
        para(f"图 1 固定名义状态并将每个扫描输入用于五步半径递推。{label}跨输入范围为 {fmt([values.min(),values.max()])}。")
    heading("5. Closed-Loop Performance Comparison Table")
    columns=["方法","Tracking RMSE","平均阶段代价","平均控制能量","实测 N 步状态违规 %","硬输入违规 %",
             "完整可行 %","认证备份 %","锥求解均值 / 最大 ms","平均 SCP 轮数"]
    def perf_line(r):
        backup=fmt(r["backup_pct"])
        values=[fmt(r[k]) for k in ("rmse","stage","effort","joint_pct","input_pct","full_pct")]
        return [names[r["method"]],*values,backup,pair(r,"solver_avg","solver_max"),fmt(r["avg_iters"])]
    for name,title in [("oscillator","振子"),("unicycle","Unicycle 走廊")]:
        case=execution["cases"][name]
        para("**"+title+"，三段式跟踪**")
        coord=0 if name=="oscillator" else 1
        para(f"共 {case['steps']} 步，每段 8 步。状态上墙为 {fmt(case['upper_wall'])}，中段参考峰值为 {fmt(case['peak'])}，起止参考位置均为 {fmt(case['terminal'][coord])}。")
        grid(columns,[perf_line(current[f"round4_{name}_{m}"]) for m in ("proposed","robust","linear","nominal")])
        gaps=status[name]["mid_phase_upper_wall_gap"]
        para("中段每个完整计划首步管投影到上墙的最小／中位余量为 "
             f"WT-BKMPC {pair(gaps['proposed'],'min','median')}，"
             f"SafEDMD-Tube {pair(gaps['robust'],'min','median')}。")
        blocks=[r for r in read("round4_segments.csv") if r["benchmark"]==name]
        phase={"safe_in":"前段","outside_reference":"中段","safe_out":"后段"}
        grid(["段","方法","RMSE","阶段代价","单步实际违规 %","完整可行 %"],
             [[phase[r["phase"]],names[r["method"]],*[fmt(r[k]) for k in
               ("rmse","stage","state_violation_pct","full_pct")]] for r in blocks])
    para("四种 MPC 各自采用模型和管道规则求解软约束 SOCP 回退。名义输入盒始终为硬约束。软解重新滚动并按原约束核验，只有通过才计入完整可行。")
    straight=perf["unicycle_straight_certificate"]
    para(f"直线用例包含 {straight['trials']} 条配对轨迹，完整可行率 {fmt(straight['full_pct'])}%，联合状态违规 {fmt(straight['joint_pct'])}%，硬输入违规 {fmt(straight['input_pct'])}%。直线用例使用较小噪声和模型内参考。")
    para("RMSE 按物理状态欧氏范数统计。机器人纵向误差转换回米，阶段代价和主表控制能量分别按优化权重和偏移输入计算。实际速度包含巡航偏置，对应能量也已存档。振子额外报告位置与归一化漂移速度 RMSE，其中漂移速度坐标为 $q-(1-F_{11})p/F_{12}$。")
    grid(["方法","每次求解均值 / 最大 ms","每步求解调用墙钟均值 / 最大 ms","完整决策均值 / 最大 ms",
          "初次 DPP 编译 ms","平均主迭代 / 种子迭代 / 接受步","最大迭代","输入 / 代价提前停次数"],
         [[name,pair(r,"mean_per_solve_ms","max_per_solve_ms"),pair(r,"solve_wall_avg","solve_wall_max"),
           pair(r,"decision_avg","decision_max"),fmt(r["compile_ms"]),pair(r,"main_avg_iters","seed_avg_iters","accepted_iters"),
           r["max_iters"],pair(r,"early_stop_input","early_stop_cost")]
          for name,r in current.items()])
    para(rf"每个时刻总计最多 {a['Pmax']} 次子问题。先求可行种子时用有松弛的方向搜索，最终只接受精确约束检查通过的计划。普通分支一致 SOCP 的松弛上界固定为零。满足 $\|\Delta\bar u\|_\infty<{fmt(design['input_stop'])}$ 或相对代价减少低于 {fmt(design['relative_cost_stop'])} 提前退出。求解耗时单列求解器原生时间、参数更新墙钟时间与端到端决策时间。")
    if (OUT/"serial_timing.csv").exists():
        serial=read("serial_timing.csv")
        grid(["单进程复测","轨迹数","单次锥求解均值 / 最大 ms","完整决策均值 / P95 / 最大 ms",
              "时间超过采样周期 %"],
             [[r["benchmark"],r["trials"],pair(r,"mean_per_solve_ms","max_per_solve_ms"),
               pair(r,"decision_avg","decision_p95","decision_max"),fmt(r["deadline_miss_pct"])]
              for r in serial])
    para(f"**边界扰动恢复。** 施加一次正支撑端点，冲击下一步误差、概率限值和支撑限值依次为 {fmt([stress['first_measured_error'],stress['first_mixed_radius'],stress['first_support_radius']])}。备份触发在 $k={fmt(stress['trigger'])}$，完整恢复在 $k={fmt(stress['recovery'])}$；恢复用时 {fmt(stress['elapsed_steps'])} 步，理论上限 {stress['limit']}。最大名义代价增量 {fmt(stress['max_J_increase'])}，平均界最大超差 {fmt(stress['max_avg_excess'])}。渐近理论界为 {fmt(stress['bound'])}，末 {stress['tail_length']} 步实测最大阶段代价为 {fmt(stress['tail_max'])}。有限尾段统计与无穷时域上界分列。")
    if stress["optimized_initial"]:
        para("压力轨迹首步执行正常优化，回溯预算固定为 1。")
    else:
        para("压力轨迹从一个已按概率管验约的完整计划开始。首步直接执行该计划，后续各步执行正常算法。推论要求已有完整计划即可。独立配对性能试验仍从通常的在线流程启动。")
    para("[压力测试逐步数据](results/stress.csv) · [构造候选记录](results/stress_design_search.csv) · [三段式配对性能与计时](results/round4_performance.csv)")
    if "solver_budget" in checked:
        budget=read("solver_budget_comparison.csv")
        para("**同预算求解复测。** 两法各在同一批 100 条配对轨迹上将 SCP 上限由 5 提至 20，回溯上限由 9 提至 16。模型、参考、管半径、预测时域和约束沿用对应主实验。以下两档耗时来自各自批次的并行测量。[配对原始指标](results/solver_budget_comparison.csv)")
        sources=meta("figure_qa.json").get("trajectory_sources",{})
        if sources.get("oscillator",{}).get("proposed","").startswith("solver_budget_"):
            para("图 3 和图 6 沿用原配对样本，WT-BKMPC 和 SafEDMD-Tube 采用 20 轮 SCP、16 次回溯上限。两条基线曲线取自主实验。同预算复测表给出两种管 MPC 的全样本结果。")
        grid(["算例","方法","SCP / 回溯上限","完整可行 %","阶段代价","RMSE","联合状态 / 硬输入违规 %","决策 P95 (ms)","超过采样周期 %"],
             [[r["benchmark"],names[r["method"]],pair(r,"Pmax","Bmax"),fmt(r["full_pct"]),
               fmt(r["stage"]),fmt(r["rmse"]),pair(r,"joint_pct","input_pct"),
               fmt(r["decision_p95"]),fmt(r["deadline_miss_pct"])] for r in budget])
    heading("6. Ablation Study Results")
    grid(["传播","平均终端管半径","平均跟踪代价","状态 RMSE","漂移速度坐标 RMSE","首次完整可行 %"],
         [[LABELS[r["method"]],*[fmt(r[k]) for k in ("tauN","stage","rmse","drift_rmse","initial_full_pct")]]
          for r in (proposed,uniform)])
    para(f"在输入加权关闭时，使用逐区最大收缩系数、增益范数、确定性上界及每个阈值的最坏风险表值。实际反馈仍使用同一调度增益。外包与输入调度的平均阶段代价相差 {fmt(float(uniform['stage'])-float(proposed['stage']))}，相对差 {fmt(checked['uniform_cost_gap_pct'])}%。")
    grid(["每锚点样本数","覆盖点数",r"$\epsilon^d$",r"$\epsilon^w$","原始风险半径 / 支撑","实际截断半径 / 支撑"],
         [[q["M"],q["L"],*[fmt(q[k]) for k in ("ed","ew","raw_ratio","capped_ratio")]] for q in sweep[:-4]])
    risk=[]
    for q in sweep[-4:]:
        alpha=float(q["alpha"])
        r=proposed if alpha==a["alpha"] else perf[f"oscillator_alpha{int(round(alpha*100)):02d}"]
        risk.append([fmt(alpha),fmt(q["capped_ratio"]),fmt(r["stage"]),fmt(r["rmse"]),fmt(r["drift_rmse"]),
                     fmt(r["approach_stage"]),fmt(r["approach_rmse"]),fmt(r["joint_pct"]),fmt(r["initial_full_pct"])])
    grid(["风险 α","截断后创新 / 支撑","平均代价","状态 RMSE","漂移速度坐标 RMSE","接近段代价",
          "接近段状态 RMSE","实测联合违规 %","首步完整可行 %"],risk)
    para("风险预算越小，概率管的容许退让越大。窗口中的实际违规和预设风险预算是两个统计量。若几个风险设置下没有观察到额外违规，图表仍保留原始经验结果。调度消融与风险扫描复用每一个初态和扰动序列。[扫描和传播数据](results/sensitivity.csv) · [闭环对照数据](results/performance.csv)")
    heading("7. Issues, Bottlenecks & Deviations")
    para(f"- **解析先验。** 振子工作域的多项式系数消去与解析耦合是严格样例的关键。该设计依赖已知的仿真器结构及扰动矩上界。识别仍从独立样本计算，状态矩阵条件数在 {fmt(a['condition'])}。数值可行容差为 {fmt(design['feasibility_tolerance'])}。")
    para(f"- **偏移机器人。** 移动坐标避开零速度并给出一个正的公共度量裕度。S 弯的参考缺陷和三项终端负裕度保留在审计表，故使用逐步测量重置、有限时域末端集合与终端权重、逐轮验约及有界回退。其经验风险和损失为有限样本测量。直线额外用例才使用完整论文终端权重、认证移位及同一套证明。")
    para("- **比较器实现。** Nominal 使用同一双线性模型和权重。SafEDMD-Tube 使用共享的双线性模型和离线增益库，状态收紧采用支撑管。Linear 使用同一数据预算和跨输入静态外包。")
    para(f"- **Pareto 的实测边界。** 本轮保留状态跟踪误差的原始定义。风险敏感度的阶段代价为 {fmt(checked['risk_stage'])}，状态 RMSE 为 {fmt(checked['risk_rmse'])}。轨迹在同一侧约束内的位置误差和节省控制能量可以朝不同方向变化。扩展指标只作补充。")
    osc_terminal=status["oscillator"]["terminal_anchor_certified"]
    robot_terminal=status["unicycle"]["terminal_anchor_certified"]
    para(f"- **终端锚点。** 振子继续使用原终端集合和终端二次代价。振子固定锚点 Assumption 4 检查为 {osc_terminal}，本轮走廊终端锚点检查为 {robot_terminal}。墙外曲线仅进入阶段代价。论文 Proposition 4 对同一可容许参考的代价下降与跟踪界仍由冻结压力用例核验。")
    robot_gap=status["unicycle"]["mid_phase_upper_wall_gap"]["proposed"]["min"]
    wt=current["round4_unicycle_proposed"]
    linear=current["round4_unicycle_linear"]
    para(f"- **未达项目。** Unicycle 的 WT-BKMPC 中段首步管与上墙最小间距为 {fmt(robot_gap)} m。图 6 纳入所有预测步后，较远的预测截面达到上墙。Linear 和 WT-BKMPC 的实测联合违规率分别为 {fmt(linear['joint_pct'])}% 和 {fmt(wt['joint_pct'])}%。")
    para("- **振子前段。** 原阶段参考输入已接近 0.20，但自由初始名义中心及其反馈修正使实际输入下探。修订后通过物理动力学反解阶段参考输入，前段先以实测状态和零初始半径寻求完整计划，同时保留原有后备流程。固定终端锚点和离线半径公式沿用原证书。")
    para("- **数值求解。** CLARABEL 在部分子问题返回近似最优状态。完整计划仍按精确动力学、半径和约束逐步验算。")
    para("- **初始条件。** 振子从认证平衡点附近的盒采样，位置和速度半宽为 0.020 和 0.018。走廊在巡航坐标下从原点纵向偏移 ±0.004、横向 [0.062, 0.076]、航向 ±0.008 的盒采样。试跑使用与正式结果不同的种子。")
    para("- **代表轨迹。** 管带在每个到达步取所有覆盖该步的完整计划预测截面的最小下界和最大上界。走廊将预测横向截面按对应实际步的纵向位置排列。线段连接离散截面。橙带空缺表示该步缺少完整计划覆盖。[预测截面](results/plotted_tube_slices.csv) · [绘图包络](results/plotted_tube_envelopes.csv)")
    para("- **图表核验。** 两图名义画布均为 3.5 × 2.75 英寸，共享图例位于画布上方。独立核验复算全部绘图区间并检查图例交叠、PDF 文字越界和栅格对象。[制图验收](results/figure_qa.json) · [统一样式](figures/style.py)")
    labels=["输入依赖","混合管传播","主动状态约束","Lyapunov 与备份","风险和输入调度消融","机器人走廊"]
    names=list(figures.keys())
    grid(["图","矢量图","PNG"],[[label,f"[PDF](figures/{figures[name].get('pdf_file',name+'.pdf')})",f"[PNG](figures/{name}.png)"]
                                for label,name in zip(labels,names)])
    processing=time.perf_counter()-start
    added=execution["seconds"]
    save("timing.json",dict(replay_seconds=added,verification_and_render_seconds=processing,total_seconds=added+processing))
    para(f"第四轮正式补跑、制图与核验合计 **{fmt(added+processing)} s**。冻结数据、证书和四组图件均通过 SHA-256 核验。[冻结清单](results/round4_frozen.json) · [独立复算](results/verification.json) · [分段结果](results/round4_segments.csv)")
    para("### 全部文件路径")
    para("以下路径相对于项目根目录。绝对路径、字节数及 SHA-256 见 [文件清单](results/file_manifest.csv)。")
    output_file=ROOT/"experiment-report.md"
    manifest=OUT/"file_manifest.csv"
    files=sorted({p for p in ROOT.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
                 | {output_file,manifest})
    for fpath in files:
        relative=fpath.relative_to(ROOT).as_posix()
        output.append(f"- [sim/{relative}]({relative})")
    output_file.write_text("\n".join(output)+"\n",encoding="utf-8")
    index=[]
    for fpath in files:
        index.append(dict(path="sim/"+fpath.relative_to(ROOT).as_posix(),absolute_path=str(fpath),
                          bytes=fpath.stat().st_size if fpath!=manifest else "",
                          sha256=hashlib.sha256(fpath.read_bytes()).hexdigest() if fpath!=manifest else "self"))
    table(manifest.name,index)
    print("Report",output_file,"files",len(files),"gates",checked["gates"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--no-render",action="store_true")
    build(render=not parser.parse_args().no_render)
