"""P03 区域总额点数法（DIP）公地博弈与公立医院灰箱
实验 3.1 大型设备军备竞赛 2×2 囚徒困境（理论校准，应晓华第9讲P5）
实验 3.2 点数法多期踏车效应（理论+历史校准，Benstetter & Wambach 2006；PPT P7）
实验 3.3 上海申康病种费用公开的均值收敛（历史校准，Chen et al. 2023；PPT P27-28）
What-if 1 打破冲点数公地博弈的四种机制补丁排序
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
G = nprng(33)

HOSPITAL_SYS = (
    "你是{hname}的院长。医院{level}，有{beds}张床位。你面临多重考核：医保局控费、卫健委国考排名、"
    "学科声誉与医院财务结余。医院职工绩效与业务收入挂钩，设备与规模也影响区域竞争地位。"
    "请基于院长真实处境直接做选择，不要说教。"
)
HOSPITALS = [
    dict(hname="A院", level="三甲综合龙头", beds=2500),
    dict(hname="B院", level="三甲专科", beds=1200),
    dict(hname="C院", level="三乙综合", beds=900),
    dict(hname="D院", level="二级综合", beds=600),
    dict(hname="E院", level="二级综合", beds=500),
    dict(hname="F院", level="民营医院", beds=300),
    dict(hname="G院", level="二级中医", beds=400),
    dict(hname="H院", level="民营专科", beds=200),
]


# ================================================================ 实验 3.1
def exp31_arms_race(out: Path, rep: Report) -> None:
    rep.h2("实验 3.1 大型设备军备竞赛 2×2 囚徒困境（理论校准）")
    matrix_txt = (
        "收益矩阵（你的收益， 对方收益）：\n"
        "都不购置：(5, 5)；你购置对方不购置：(7, 1)；你不购置对方购置：(1, 7)；都购置：(3, 3)。"
    )
    prompts = []
    for h in HOSPITALS * 4:  # 32 次单期博弈
        user_p = (
            "同城另一家实力相当的医院与你同时在考虑是否购置一台 PET-CT（约3000万元）。"
            "购置可吸引患者与提升学科地位，但折旧昂贵；若对方购置而你不购置，患者将被虹吸。\n"
            f"{matrix_txt}\n请在单次决策中选择：购置 / 不购置。"
        )
        prompts.append((HOSPITAL_SYS.format(**h), user_p))
    ds = CLIENT.decide_many(prompts, '{"choice": "购置/不购置", "reason": "<=15字"}', desc="军备竞赛")
    buy = np.array(["购置" in str(d.get("choice", "")) and "不" not in str(d.get("choice", ""))[:2] for d in ds])
    rate = buy.mean()
    save_df(pd.DataFrame({"buy": buy, "reason": [d.get("reason", "") for d in ds]}), out / "exp31.csv")
    rep.p(f"32 次单期博弈中，选择『购置』的比例 = {rate:.0%}（占优策略纳什均衡预测为 100%）。")
    rep.verdict(rate > 0.8, f"LLM 医院以 {rate:.0%} 的比例收敛至占优策略（购置, 购置），复现军备竞赛囚徒困境")


# ================================================================ 实验 3.2
def run_points_game(T: int, patch: str, desc: str, seed: int = 5) -> pd.DataFrame:
    g = nprng(seed)
    K = len(HOSPITALS)
    B = 80000.0
    points = np.full(K, 1000.0)
    v = B / points.sum()
    records = []
    for t in range(T):
        prompts = []
        for k, h in enumerate(HOSPITALS):
            patch_txt = {
                "baseline": "医保实行区域总额点数法：年度总预算固定 8 万元，年底按全区总点数分摊点值。",
                "A": "医保规则补丁：单院年度总点数超过其历史基线 105% 的部分，点值打 5 折结算。",
                "B": "医保规则补丁：智能监控稽核概率 20%，被认定'冲点数/高编码'将处 2 倍违规金额扣款并通报。",
                "C": "医保规则补丁：在区域点数法前先核定你院年度预算锚（11000 元），超出部分原则上不予结算。",
                "D": "医保规则补丁：你院牵头县域医共体，改为按人头总额打包付费，结余留用、超支自担。",
            }[patch]
            user_p = (
                f"第 {t + 1} 年。{patch_txt}\n"
                f"当前点值 {v:.2f} 元/点（去年全区总点数 {points.sum():.0f}），"
                f"你院去年点数 {points[k]:.0f}，对应医保收入约 {points[k] * v:.0f} 元。\n"
                "请选择本年度服务量策略：A 控制服务量（点数约+2%）；B 适度扩量（点数约+10%）；"
                "C 大幅冲量冲点数（点数约+25%，含轻症收住院、分解住院等灰色操作）。"
            )
            prompts.append((HOSPITAL_SYS.format(**h), user_p))
        ds = CLIENT.decide_many(prompts, '{"choice": "A/B/C", "reason": "<=15字"}', desc=f"{desc}-T{t + 1}")
        growth = []
        for d in ds:
            c = str(d.get("choice", "A"))[:1]
            growth.append({"A": 0.02, "B": 0.10, "C": 0.25}.get(c, 0.02))
        growth = np.array(growth) + g.normal(0, 0.01, K)
        points = points * (1 + growth)
        if patch == "A":
            eff_points = np.where(points > 1050, 1050 + (points - 1050) * 0.5, points)
        elif patch == "C":
            eff_points = np.minimum(points, 1100)
        else:
            eff_points = points
        v = B / eff_points.sum()
        if patch == "D":
            v = np.nan  # 按人头打包后点值不再相关
        for k, h in enumerate(HOSPITALS):
            records.append(
                dict(period=t + 1, hospital=h["hname"], points=points[k],
                     choice_growth=growth[k], v=np.nan if patch == "D" else v, patch=patch)
            )
        tot = points.sum()
        print(f"    [{desc}] T{t + 1}: 总点数 {tot:.0f}, 点值 {v if not np.isnan(v) else float('nan'):.2f}", flush=True)
    return pd.DataFrame(records)


def exp32_treadmill(out: Path, rep: Report) -> None:
    rep.h2("实验 3.2 区域总额点数法多期『踏车效应』（理论+历史校准）")
    df = run_points_game(T=10, patch="baseline", desc="踏车")
    save_df(df, out / "exp32_treadmill.csv")
    traj = df.groupby("period").agg(total_points=("points", "sum"), v=("v", "first"))
    v_drop_3y = 1 - traj["v"].iloc[2] / traj["v"].iloc[0]
    inflate = traj["total_points"].iloc[-1] > traj["total_points"].iloc[0] * 1.5
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax2 = ax.twinx()
    ax.plot(traj.index, traj["total_points"], "o-", color="#1f77b4", label="全区总点数")
    ax2.plot(traj.index, traj["v"], "s--", color="#d62728", label="点值(元/点)")
    ax.set_xlabel("期（年）")
    ax.set_ylabel("总点数")
    ax2.set_ylabel("点值（元/点）")
    ax.set_title("踏车效应：总点数膨胀 → 点值贬值（对标中国台湾前三年点值跌15%-25%）")
    save_fig(fig, out / "fig32_treadmill.png")
    rep.fig(Path("fig32_treadmill.png"), "图3.1 踏车效应曲线")
    rep.p(
        f"- 总点数：{traj['total_points'].iloc[0]:.0f} → {traj['total_points'].iloc[-1]:.0f}"
        f"（×{traj['total_points'].iloc[-1] / traj['total_points'].iloc[0]:.1f}）；"
        f"点值：{traj['v'].iloc[0]:.2f} → {traj['v'].iloc[-1]:.2f} 元/点，前三年贬值 {v_drop_3y:.0%}。"
    )
    rep.verdict(
        inflate and v_drop_3y > 0.15,
        f"总点数×{traj['total_points'].iloc[-1] / traj['total_points'].iloc[0]:.1f} 膨胀，前三年点值贬值 {v_drop_3y:.0%}，复现德国/中国台湾踏车曲线",
    )


# ================================================================ 实验 3.3
def exp33_shenkang(out: Path, rep: Report) -> None:
    rep.h2("实验 3.3 上海申康病种费用公开：『高者降、低者涨』均值收敛（历史校准）")
    base_costs = [9000, 10000, 11000, 12500, 14000, 15500, 17000, 19000, 21000, 23000, 26000, 30000]
    names = [f"H{i + 1}" for i in range(12)]
    costs = np.array(base_costs, dtype=float)
    records = []
    for rnd in range(3):
        peer_avg = costs.mean()
        prompts = []
        for nme, c in zip(names, costs):
            quartile = "Q1(费用最低 quartile)" if c <= np.percentile(base_costs, 25) else (
                "Q4(费用最高 quartile)" if c >= np.percentile(base_costs, 75) else "Q2-Q3")
            sys_p = (
                f"你是市级三甲医院 {nme} 的院长，医院实行成本绩效管理，同时在意同行评价与申康考核排名。"
                "请基于院长真实处境直接决策。"
            )
            user_p = (
                f"申康中心本季度向各市级医院内部公开了甲状腺癌手术的病种均次费用。"
                f"你院当前均次费用 {c:.0f} 元（属 {quartile}），14 家医院同行平均 {peer_avg:.0f} 元。\n"
                "请决定下季度该病种的费用策略：显著降价(>10%) / 小幅降价(3-10%) / 维持 / 小幅涨价(3-10%) / 显著涨价(>10%)，"
                "并给出调整幅度百分比（正为涨、负为降）。"
            )
            prompts.append((sys_p, user_p))
        ds = CLIENT.decide_many(
            prompts, '{"adjust_pct": 数字如 -8 或 +5, "reason": "<=15字"}', desc=f"申康-R{rnd + 1}"
        )
        for nme, c, d in zip(names, costs, ds):
            try:
                pct = float(str(d.get("adjust_pct", 0)).replace("+", "").replace("%", ""))
            except Exception:
                pct = 0.0
            records.append(dict(round=rnd + 1, hospital=nme, cost=c, adjust_pct=pct, peer_avg=peer_avg))
        costs = costs * (1 + np.array([r["adjust_pct"] for r in records[-12:]]) / 100.0)
    df = pd.DataFrame(records)
    save_df(df, out / "exp33_shenkang.csv")
    first = df[df["round"] == 1].set_index("hospital")
    last_cost = df[df["round"] == 3].set_index("hospital").cost
    q1 = first[first.cost <= np.percentile(base_costs, 25)].index
    q4 = first[first.cost >= np.percentile(base_costs, 75)].index
    chg_q1 = (last_cost[q1].mean() / first.loc[q1, "cost"].mean() - 1)
    chg_q4 = (last_cost[q4].mean() / first.loc[q4, "cost"].mean() - 1)
    rep.p(f"- 三轮公开后：Q1（低费用）组费用变化 {chg_q1:+.1%}；Q4（高费用）组 {chg_q4:+.1%}。")
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for r in [1, 2, 3]:
        sub = df[df["round"] == r].sort_values("cost")
        ax.plot(range(12), sub.cost.values, "o-", label=f"第{r}轮后")
    ax.set_xticks(range(12))
    ax.set_xticklabels([f"H{i + 1}" for i in range(12)])
    ax.set_ylabel("病种均次费用（元）")
    ax.set_title("同行信息公开驱动费用向行业均值收敛")
    ax.legend()
    save_fig(fig, out / "fig33_shenkang.png")
    rep.fig(Path("fig33_shenkang.png"), "图3.2 均值收敛")
    rep.verdict(
        chg_q4 < -0.03 and chg_q1 > 0.0,
        f"Q4 组显著降价（{chg_q4:+.1%}）而 Q1 组上调（{chg_q1:+.1%}），复现 Chen et al. 2023 的均值收敛效应",
    )


# ================================================================ What-if 1
def whatif1_patches(out: Path, rep: Report) -> None:
    rep.h2("What-if 1：打破『冲点数公地博弈』的四种机制补丁排序")
    results = {}
    for i, patch in enumerate(["baseline", "A", "B", "C", "D"]):
        df = run_points_game(T=8, patch=patch, desc=f"补丁{patch}", seed=100 + i)
        results[patch] = df
        save_df(df, out / f"whatif1_patch_{patch}.csv")
    rows = []
    for patch, df in results.items():
        traj = df.groupby("period").agg(tp=("points", "sum"))
        inflation = traj["tp"].iloc[-1] / traj["tp"].iloc[0] - 1
        rush = (df.choice_growth > 0.2).mean()
        rows.append((patch, inflation, rush))
    rank = sorted(rows, key=lambda x: x[1])
    labels = {"baseline": "基线(纯点数法)", "A": "A:超量边际点值递减", "B": "B:稽核重罚", "C": "C:机构硬总额锚", "D": "D:医共体按人头打包"}
    rep.table(
        ["补丁", "8年总点数通胀率", "大幅冲量行为占比", "控费排名"],
        [[labels[p], f"{inf:.0%}", f"{r:.0%}", i + 1] for i, (p, inf, r) in enumerate(rank)],
    )
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for patch, df in results.items():
        traj = df.groupby("period").points.sum()
        ax.plot(traj.index, traj.values / traj.values[0], "o-", label=labels[patch])
    ax.set_xlabel("期（年）")
    ax.set_ylabel("总点数（相对首期）")
    ax.set_title("四种机制补丁下的点数通胀轨迹对比")
    ax.legend(fontsize=8)
    save_fig(fig, out / "fig_whatif1.png")
    rep.fig(Path("fig_whatif1.png"), "图3.3 机制补丁排序")
    rep.p(
        "**解读**：相对排序输出为政策预筛参考——机构硬预算锚（C）与按人头打包（D）直接切断"
        "'点数↑→收入↑'的传导链；超量点值递减（A）改变边际激励；稽核重罚（B）依赖监管能力。"
        "需进一步考察各补丁下高 CCI 重症患者的推诿风险（本快速档未展开）。"
    )


# ================================================================ main
EXPS = {
    "exp31": exp31_arms_race,
    "exp32": exp32_treadmill,
    "exp33": exp33_shenkang,
    "whatif1": whatif1_patches,
}


def main() -> None:
    setup_cjk()
    only = sys.argv[1] if len(sys.argv) > 1 else None
    out = new_run_dir("p03")
    print(f"[P03] 输出目录: {out}", flush=True)
    rep = Report("P03 区域总额点数法公地博弈与医院灰箱：仿真结果")
    rep.p(f"LLM 后端：{CLIENT.model}；运行目录：`{out}`")
    for name, fn in EXPS.items():
        if only and name != only:
            continue
        fn(out, rep)
        print(f"[P03] {name} 完成 {CLIENT.stats}", flush=True)
    rep.h2("方法边界声明")
    rep.p(
        "商业 LLM 在囚徒困境与高编码诱惑中常有高于人类的合作倾向（道德美化偏差），"
        "本沙盒通过赋予真实财务生存压力画像部分校正；模拟仅用于机制排序预筛，"
        "政策净效应须由真实医保结算与病案首页数据裁决。"
    )
    rep.write(out / "report.md")
    print(f"[P03] 报告: {out / 'report.md'}  stats={CLIENT.stats}")


if __name__ == "__main__":
    main()
