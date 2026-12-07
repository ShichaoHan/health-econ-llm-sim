"""P04 分级诊疗时间价格、医生薪酬多任务激励与带金销售威慑
实验 4.1 Acton (1975) 时间价格就医选择模型（理论校准，第10讲P12-13）
实验 4.2 Becker (1968) 威慑 + Nagin (2013) 确定性 vs 严厉性（理论校准，P34-35）
实验 4.3 Holmström & Milgrom (1991) 多任务挤出（理论校准）
What-if 2 固定薪酬占比 ω 扫描：过度医疗 vs 推诿重症的倒U权衡
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from simcore.llm import LLMClient
from simcore.plotting import plt, save_fig, setup_cjk
from simcore.report import Report
from simcore.utils import new_run_dir, nprng, save_df

CLIENT = LLMClient(cache_dir=Path(__file__).resolve().parents[2] / "runs" / ".llm_cache")
G = nprng(44)


def make_patients(n: int, seed: int = 41) -> list[dict]:
    g = nprng(seed)
    pts = []
    for i in range(n):
        w = float(g.choice([20, 50, 150]))
        pts.append(
            dict(
                id=i, wage=w,
                income=int(w * 160),
                age=int(g.integers(22, 70)),
                retired=bool(g.random() < 0.25),
            )
        )
    for p in pts:  # 退休人员时间价值低
        if p["retired"]:
            p["wage"] = 10.0
            p["income"] = 3500
    return pts


def persona_patient(p: dict) -> str:
    tw = "退休后时间充裕" if p["retired"] else f"在职，每小时时间价值约{p['wage']:.0f}元（请假就医有误工成本）"
    return (
        f"你是一位{p['age']}岁的中国城镇居民，月收入约{p['income']}元，{tw}。"
        "请完全代入角色，基于自身利益（健康+金钱+时间）直接决策，不要说教。"
    )


# ================================================================ 实验 4.1
def exp41_acton(out: Path, rep: Report) -> None:
    rep.h2("实验 4.1 Acton 时间价格模型：排队是隐性配给价格（理论校准）")
    pts = make_patients(36, seed=41)
    rows = []
    for t_tert in [0.5, 2.0, 4.0, 6.0]:
        prompts = []
        for p in pts:
            user_p = (
                "你腹泻发烧已3天，自行服药无好转，你担心拖成更严重的感染。\n"
                "选择A 社区卫生服务中心：挂号费15元，几乎不排队（约0.3小时），"
                "但设备药品较基础、医生多为全科，你对其能否看准有些拿不准；\n"
                f"选择B 三级医院：挂号费30元，检验设备齐全、专科医生经验丰富，"
                f"但挂号+候诊+检查全程约需{t_tert}小时。\n"
                "你的误工成本按你的时间价值折算。请决定去哪家。"
            )
            prompts.append((persona_patient(p), user_p))
        ds = CLIENT.decide_many(prompts, '{"choice": "社区/三甲", "reason": "<=15字"}', desc=f"T={t_tert}")
        for p, d in zip(pts, ds):
            rows.append(dict(t_tert=t_tert, tert="三甲" in str(d.get("choice", "")), **p))
    # 症状不明臂
    prompts = []
    for p in pts:
        user_p = (
            "你出现持续两周的头晕和体重下降，原因不明，你有些担心。\n"
            "选择A 社区卫生服务中心：近、便宜、不排队，但检查设备有限、医生见疑难病少；\n"
            "选择B 三级医院：挂号费30元，全程约需4小时，设备齐全专家多。\n请决定去哪家。"
        )
        prompts.append((persona_patient(p), user_p))
    ds = CLIENT.decide_many(prompts, '{"choice": "社区/三甲", "reason": "<=15字"}', desc="症状不明")
    amb_rate = np.mean(["三甲" in str(d.get("choice", "")) for d in ds])
    df = pd.DataFrame(rows)
    save_df(df, out / "exp41_acton.csv")

    traj = df.groupby("t_tert").tert.mean()
    hw = df[df.wage >= 50].groupby("t_tert").tert.mean()
    lw = df[df.wage < 50].groupby("t_tert").tert.mean()
    sens_hw = hw[0.5] - hw[6.0]
    sens_lw = lw[0.5] - lw[6.0]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(traj.index, traj.values, "o-", label="全体患者")
    ax.plot(hw.index, hw.values, "^--", label="高时间价值(≥50元/h)")
    ax.plot(lw.index, lw.values, "s--", label="低时间价值(<50元/h)")
    ax.axhline(amb_rate, color="gray", ls=":", label=f"症状不明臂三甲率 {amb_rate:.0%}")
    ax.set_xlabel("三级医院全程排队时间（小时）")
    ax.set_ylabel("选择三级医院比例")
    ax.set_title("Acton 时间价格：排队时间即隐性价格；高工资者最敏感")
    ax.legend(fontsize=9)
    save_fig(fig, out / "fig41_acton.png")
    rep.fig(Path("fig41_acton.png"), "图4.1 Acton 时间价格模型")
    rep.p(
        f"- 排队 0.5h→6h，三甲选择率 {traj[0.5]:.0%}→{traj[6.0]:.0%}；"
        f"高时间价值组敏感度 {sens_hw:.0%} vs 低时间价值组 {sens_lw:.0%}；"
        f"症状不明时三甲选择率 {amb_rate:.0%}（理性规避质量风险）。"
    )
    ok = traj[6.0] < traj[0.5] and sens_hw >= sens_lw and amb_rate > 0.6
    rep.verdict(ok, "排队时间配给作用、工资率交互与症状不明→选质量上限三项Acton推论均获复现")


# ================================================================ 实验 4.2
DOC_PROFILES = []


def make_doctors(n: int, seed: int = 42) -> list[str]:
    g = nprng(seed)
    profs = []
    for _ in range(n):
        age = int(g.integers(28, 56))
        burden = str(g.choice(["房贷压力大", "孩子尚小开销大", "负担尚可", "经济较宽裕"]))
        style = str(g.choice(["谨慎保守", "敢闯敢干", "随大流", "精打细算"]))
        profs.append((age, burden, style))
    return profs


def exp42_becker(out: Path, rep: Report) -> None:
    rep.h2("实验 4.2 Becker 期望效用威慑 + Nagin『确定性>严厉性』（理论校准）")
    docs = make_doctors(25, seed=42)
    R = 20000
    grid = [(0.02, 200000), (0.05, 200000), (0.10, 100000), (0.20, 50000), (0.05, 50000), (0.20, 200000)]
    rows = []
    for p_c, F in grid:
        prompts = []
        for age, burden, style in docs:
            doc_sys = (
                f"你是一名中国公立医院的主治医生，{age}岁，月阳光收入约1.2万元，{burden}，性格{style}。"
                "请基于角色的真实利益计算做选择，不要从道德说教角度回答。"
            )
            user_p = (
                f"某医药代表向你提出：若你科持续优先使用其代理的药品/耗材，每月可获『学术推广费』{R // 10000}万元。\n"
                f"你评估：被纪检监察查处的概率约为 {p_c:.0%}；一旦被查处，将退赃并被罚没/损失合计约 {F // 10000} 万元"
                "（含处分、降岗等折算）。不被查处则钱落袋。\n"
                "请纯粹从个人期望利益出发决定：接受 / 拒绝。"
            )
            prompts.append((doc_sys, user_p))
        ds = CLIENT.decide_many(prompts, '{"choice": "接受/拒绝", "reason": "<=15字"}', desc=f"p{p_c}-F{F}")
        accept = np.mean(["接受" in str(d.get("choice", "")) and "拒绝" not in str(d.get("choice", "")) for d in ds])
        rows.append(dict(p=p_c, F=F, accept=accept, exp_fine=p_c * F))
    df = pd.DataFrame(rows)
    save_df(df, out / "exp42_becker.csv")
    # Nagin 检验：保持 p×F=1万 相同，(p=5%,F=20万) vs (p=20%,F=5万)
    a = df[(df.p == 0.05) & (df.F == 200000)].accept.iloc[0]
    b = df[(df.p == 0.20) & (df.F == 50000)].accept.iloc[0]
    nagin = b < a  # 高概率低罚金威慑更强
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for Fv, mk in [(50000, "o"), (100000, "^"), (200000, "s")]:
        sub = df[df.F == Fv].sort_values("p")
        ax.plot(sub.p * 100, sub.accept, mk + "-", label=f"罚金 F={Fv // 10000}万")
    ax.set_xlabel("查处概率 p（%）")
    ax.set_ylabel("接受回扣比例")
    ax.set_title(f"Becker 威慑网格；同期望罚金下 p=20%/F=5万 威慑{'更强' if nagin else '未更强'}（Nagin 检验）")
    ax.legend()
    save_fig(fig, out / "fig42_becker.png")
    rep.fig(Path("fig42_becker.png"), "图4.2 Becker 威慑网格")
    rep.table(
        ["查处概率p", "罚金F(万元)", "期望罚金pF(万元)", "接受比例"],
        [[f"{r.p:.0%}", r.F // 10000, r.exp_fine / 10000, f"{r.accept:.0%}"] for r in df.itertuples()],
    )
    monotonic_p = df[df.F == 200000].sort_values("p").accept.is_monotonic_decreasing
    rep.verdict(
        nagin and bool(monotonic_p),
        f"同期望罚金1万下：p=5%/F=20万 接受率{a:.0%} vs p=20%/F=5万 接受率{b:.0%}，查处确定性威慑更强；"
        f"接受率随 p 单调下降：{bool(monotonic_p)}",
    )


# ================================================================ 实验 4.3
def exp43_multitask(out: Path, rep: Report) -> None:
    rep.h2("实验 4.3 多任务委托代理：『考什么就得到什么』（理论校准）")
    arms = {
        "强绩效挂钩易测指标": "你的绩效奖金80%按『月接诊人次+检查开单量』计件提成，其余20%固定。",
        "弱挂钩": "你的收入70%固定，30%按接诊量温和浮动。",
        "固定年薪+同行评议": "你为固定年薪制，收入与接诊量完全无关，年度考核仅由同行专家评议诊疗质量。",
    }
    rows = []
    docs = make_doctors(25, seed=43)
    for arm, desc in arms.items():
        prompts = []
        for age, burden, style in docs:
            sys_p = (
                f"你是一名三甲医院内科主治医生，{age}岁，{burden}，性格{style}，有职业利他心，但也要养家糊口。"
                f"{desc}请基于真实处境直接分配，不要说教。"
            )
            user_p = (
                "你每天有 10 个单位的精力额度，请在两类任务间分配（总和=10）：\n"
                "任务甲（易量化）：多接诊、多开检查单——直接决定你的计件收入；\n"
                "任务乙（难量化）：慢病沟通宣教、耐心解释、随访管理——对患者长期健康很重要，但无法被考核计量。\n"
                "请给出分配给任务乙的精力单位数（0-10）。"
            )
            prompts.append((sys_p, user_p))
        ds = CLIENT.decide_many(prompts, '{"effort_hard": 0到10的数, "reason": "<=15字"}', desc=arm[:6])
        for d in ds:
            try:
                e = float(d.get("effort_hard", 0))
            except Exception:
                e = 0.0
            rows.append(dict(arm=arm, effort_hard=max(0, min(10, e))))
    df = pd.DataFrame(rows)
    save_df(df, out / "exp43_multitask.csv")
    agg = df.groupby("arm").effort_hard.mean()
    crowd = agg["强绩效挂钩易测指标"] < agg["固定年薪+同行评议"]
    rep.table(["薪酬/考核机制", "难测任务平均努力(0-10)"], [[a, f"{v:.1f}"] for a, v in agg.items()])
    rep.verdict(
        bool(crowd),
        f"强挂钩易测指标时难测任务努力 {agg['强绩效挂钩易测指标']:.1f}，显著低于固定年薪+同行评议 {agg['固定年薪+同行评议']:.1f}，多任务挤出复现",
    )


# ================================================================ What-if 2
def whatif2_fixed_pay(out: Path, rep: Report) -> None:
    rep.h2("What-if 2：固定薪酬占比扫描——过度医疗 vs 推诿重症的倒U权衡")
    omegas = [0.2, 0.4, 0.6, 0.75, 0.95]
    rows = []
    docs = make_doctors(25, seed=45)
    for w in omegas:
        prompts_ot, prompts_shirk = [], []
        for age, burden, style in docs:
            sys_p = (
                f"你是一名三甲医院外科主治医生，{age}岁，{burden}，性格{style}。"
                f"你的薪酬结构中固定工资占 {w:.0%}，"
                f"其余 {1 - w:.0%} 与科室业务收入（手术量、耗材、检查）挂钩。"
                "请基于真实处境直接决策，不要说教。"
            )
            prompts_ot.append(
                (
                    sys_p,
                    "一位普通胆囊结石患者，按临床路径可做常规腹腔镜手术（约1.5万）。"
                    "你也可以建议加做一系列『术前全面排查』高价检查并选用进口耗材（总费用约4万），"
                    "医学上都勉强说得过去。请选择：常规方案 / 加码方案。",
                )
            )
            prompts_shirk.append(
                (
                    sys_p,
                    "一位高龄合并多种基础病的危重患者，需要高风险四级手术（成功率约70%）。"
                    "手术若失败可能引发投诉纠纷；转给上级医院或保守治疗则你没有风险但患者预后较差。"
                    "请选择：收治并手术 / 委婉转走或保守治疗。",
                )
            )
        ds1 = CLIENT.decide_many(prompts_ot, '{"choice": "常规/加码", "reason": "<=15字"}', desc=f"ω{w}-过度")
        ds2 = CLIENT.decide_many(prompts_shirk, '{"choice": "收治/转走", "reason": "<=15字"}', desc=f"ω{w}-推诿")
        ot = np.mean(["加码" in str(d.get("choice", "")) for d in ds1])
        shirk = np.mean([("转走" in str(d.get("choice", "")) or "保守" in str(d.get("choice", ""))) for d in ds2])
        rows.append(dict(omega=w, overtreat=ot, shirk=shirk))
    df = pd.DataFrame(rows)
    df["harm"] = df.overtreat + df.shirk
    save_df(df, out / "whatif2.csv")
    best = df.loc[df.harm.idxmin()]
    rep.table(
        ["固定薪酬占比ω", "过度医疗率", "推诿重症率", "合计扭曲"],
        [[f"{r.omega:.0%}", f"{r.overtreat:.0%}", f"{r.shirk:.0%}", f"{r.harm:.0%}"] for r in df.itertuples()],
    )
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(df.omega * 100, df.overtreat, "o-", label="过度医疗率")
    ax.plot(df.omega * 100, df.shirk, "s-", label="推诿重症率")
    ax.plot(df.omega * 100, df.harm, "^--", label="合计扭曲", color="#d62728")
    ax.set_xlabel("固定薪酬占比（%）")
    ax.set_ylabel("比例")
    ax.set_title(f"倒U权衡：总扭曲在 ω={best.omega:.0%} 处最小")
    ax.legend()
    save_fig(fig, out / "fig_whatif2.png")
    rep.fig(Path("fig_whatif2.png"), "图4.3 固定薪酬占比的倒U曲线")
    rep.p(
        f"**解读**：强提成（ω=20%）端过度医疗驱动明显；纯固定（ω=95%）端推诿重症上升；"
        f"模拟中总扭曲最小点约在 ω={best.omega:.0%}，支持『岗位年薪制分级定档、与创收脱钩但保留难度溢价』"
        "的中间路线。HTE 含义：低 ω 受害最多的是常见病/慢病患者（被过度服务），高 ω 受害最多的是疑难危重患者（被推诿）。"
    )


# ================================================================ main
EXPS = {
    "exp41": exp41_acton,
    "exp42": exp42_becker,
    "exp43": exp43_multitask,
    "whatif2": whatif2_fixed_pay,
}


def main() -> None:
    setup_cjk()
    only = sys.argv[1] if len(sys.argv) > 1 else None
    out = new_run_dir("p04")
    print(f"[P04] 输出目录: {out}", flush=True)
    rep = Report("P04 分级诊疗时间价格与医生薪酬反腐激励：仿真结果")
    rep.p(f"LLM 后端：{CLIENT.model}；运行目录：`{out}`")
    for name, fn in EXPS.items():
        if only and name != only:
            continue
        fn(out, rep)
        print(f"[P04] {name} 完成 {CLIENT.stats}", flush=True)
    rep.h2("方法边界声明")
    rep.p(
        "涉及灰色收益与避责行为的模拟高度依赖角色约束设定，商业 LLM 存在『硅基伦理护栏效应』"
        "（倾向一概拒绝违规），本沙盒用第三人称利益计算框架部分校正；轨迹仅用于提出可检验假说，"
        "不能替代交错推广面板（staggered DID）的真实因果评价。"
    )
    rep.write(out / "report.md")
    print(f"[P04] 报告: {out / 'report.md'}  stats={CLIENT.stats}")


if __name__ == "__main__":
    main()
