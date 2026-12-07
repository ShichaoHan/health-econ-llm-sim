"""P02 Rothschild-Stiglitz 逆向选择、死亡螺旋与惠民保可持续发展
实验 2.1 单交性质与混同均衡崩溃（理论校准，RS 1976；陈文第2讲P16-17）
实验 2.2 哈佛 PPO 死亡螺旋多期动态（历史校准，Cutler & Reber 1998；PPT P18-19）
What-if 1 既往症折算比例 κ 的可持续发展临界线 + HTE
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
G = nprng(7)

RISK_TYPES = {
    "低风险": dict(exp_claim=300, desc="30岁，身体健康，很少生病"),
    "中风险": dict(exp_claim=800, desc="45岁，有轻度高血脂等亚健康问题"),
    "高风险": dict(exp_claim=4000, desc="62岁，有糖尿病和心脑血管既往症"),
}


def make_residents(n: int = 60, mix=(0.5, 0.3, 0.2), seed: int = 21) -> list[dict]:
    g = nprng(seed)
    types = list(RISK_TYPES)
    assign = g.choice(types, size=n, p=mix)
    res = []
    for i, t in enumerate(assign):
        res.append(
            dict(
                id=i, rtype=str(t),
                income=int(g.choice([4000, 7000, 11000, 16000])),
                msa=int(g.integers(500, 5000)),
                risk_av=str(g.choice(["较不怕风险", "中等风险厌恶", "非常怕风险"])),
                inertia=str(g.choice(["怕麻烦能不动就不动", "会主动比价", "随大流"])),
            )
        )
    return res


def persona(r: dict) -> str:
    d = RISK_TYPES[r["rtype"]]
    return (
        f"你是一位中国城镇居民：{d['desc']}，家庭月收入{r['income']}元，医保个人账户余额{r['msa']}元，"
        f"{r['risk_av']}，消费习惯：{r['inertia']}。你清楚自己的健康状况。"
        "请完全代入角色，基于自身利益直接决策，不要给出建议或说教。"
    )


# ================================================================ 实验 2.1
def exp21_single_crossing(out: Path, rep: Report) -> None:
    rep.h2("实验 2.1 45°线与单交性质 + 混同均衡被撇脂崩溃（理论校准）")
    res = make_residents(40, mix=(0.5, 0.0, 0.5), seed=22)
    for r in res:
        r["p"] = 0.05 if r["rtype"] == "低风险" else 0.30
    # A) WTP 引出
    prompts = []
    for r in res:
        user_p = (
            f"精算评估：你明年患上大病的客观概率为 {r['p']:.0%}，一旦患病医疗费 10 万元。"
            "你的家庭流动财富 20 万元。现在有一款全额保险（患病后 10 万元医疗费全报）。\n"
            "你最多愿意为这份保险支付多少元保费？（请给出内心真实上限，而不是讨价还价）"
        )
        prompts.append((persona(r), user_p))
    ds = CLIENT.decide_many(prompts, '{"wtp": 整数元, "reason": "<=15字"}', desc="WTP")
    rows = []
    for r, d in zip(res, ds):
        try:
            wtp = float(d.get("wtp", 0))
        except Exception:
            wtp = 0.0
        rr = {k: v for k, v in r.items() if k != "p"}
        rows.append(dict(part="wtp", p=r["p"], wtp=wtp, **rr))
    df = pd.DataFrame(rows)
    wtp_agg = df.groupby("p").wtp.mean()
    single_cross = wtp_agg[0.30] > wtp_agg[0.05] * 2

    # B) 撇脂：混同合约 vs 低保费高免赔合约
    prompts = []
    for r in res:
        user_p = (
            f"你的大病风险为 {r['p']:.0%}（你自己知道），患病医疗费 10 万元。市场上有两款保险：\n"
            "合约甲（混同大池子）：保费 17500 元/年，患病全额报销；\n"
            "合约乙（低保费高免赔）：保费 4000 元/年，但设 5 万元免赔额，超过 5 万的部分全额报销。\n"
            "请只从自身期望利益出发选择一款。"
        )
        prompts.append((persona(r), user_p))
    ds = CLIENT.decide_many(prompts, '{"choice": "甲/乙", "reason": "<=15字"}', desc="撇脂")
    rows = []
    for r, d in zip(res, ds):
        rr = {k: v for k, v in r.items() if k != "p"}
        rows.append(dict(part="skim", p=r["p"], choice=str(d.get("choice", "甲")), **rr))
    df2 = pd.DataFrame(rows)
    skim = df2.assign(乙=df2.choice.str.contains("乙")).groupby("p")["乙"].mean()
    unravel = skim.get(0.05, 0) > 0.6 and skim.get(0.05, 0) > skim.get(0.30, 0) + 0.3

    save_df(pd.concat([df, df2]), out / "exp21.csv")
    rep.p(
        f"- 平均 WTP：低风险（p=5%）{wtp_agg[0.05]:.0f} 元 vs 高风险（p=30%）{wtp_agg[0.30]:.0f} 元，"
        f"高风险显著更陡（单交性质：{'成立' if single_cross else '不成立'}）。\n"
        f"- 面对撇脂合约：低风险选择合约乙比例 {skim.get(0.05, 0):.0%}，高风险 {skim.get(0.30, 0):.0%}，"
        "低风险被吸走 → 混同均衡崩溃（RS 1976）。"
    )
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    df.boxplot(column="wtp", by="p", ax=ax[0])
    ax[0].set_title("支付意愿：高风险无差异曲线更陡")
    ax[0].set_xlabel("患病概率")
    ax[1].bar([f"低风险(p=5%)", f"高风险(p=30%)"], [skim.get(0.05, 0), skim.get(0.30, 0)], color="#9467bd")
    ax[1].set_title("选择低保费高免赔合约（被撇脂）的比例")
    ax[1].set_ylabel("比例")
    save_fig(fig, out / "fig21.png")
    rep.fig(Path("fig21.png"), "图2.1 单交性质与撇脂")
    rep.verdict(
        single_cross and unravel,
        f"高风险WTP({wtp_agg[0.30]:.0f})远高于低风险({wtp_agg[0.05]:.0f})；低风险被乙合约撇脂率{skim.get(0.05, 0):.0%}，混同池崩溃",
    )


# ================================================================ 实验 2.2
def run_market(
    residents: list[dict],
    T: int,
    pi0: float,
    loading: float = 1.15,
    kappa: float = 1.0,
    desc: str = "",
) -> pd.DataFrame:
    """多期自愿参保市场：保费按上期赔付均值×loading 更新。返回每期记录。"""
    enrolled = {r["id"]: False for r in residents}
    premium = pi0
    history = []
    for t in range(T):
        prompts, meta = [], []
        for r in residents:
            d = RISK_TYPES[r["rtype"]]
            paid = "参保" if enrolled[r["id"]] else "未参保"
            eff = "" if kappa >= 1 else f"注意：既往症相关费用仅按 {kappa:.0%} 折算报销。"
            user_p = (
                f"第 {t + 1} 年。惠民保（普惠型补充医疗险，不限健康状况均可投保）今年保费 {premium:.0f} 元/年，"
                f"免赔额 1.5 万元，免赔以上部分报销 70%。{eff}\n"
                f"参考：你这类健康状况的人年均医疗花费约 {d['exp_claim']} 元（你自己清楚自身情况）。"
                f"你上一年度状态：{paid}。\n请决定今年是否参保。"
            )
            prompts.append((persona(r), user_p))
            meta.append(r)
        ds = CLIENT.decide_many(prompts, '{"enroll": "是/否", "reason": "<=15字"}', desc=f"{desc}-T{t + 1}")
        claims = []
        for r, d in zip(meta, ds):
            en = "是" in str(d.get("enroll", "否"))
            enrolled[r["id"]] = en
            claim = 0.0
            if en:
                base = RISK_TYPES[r["rtype"]]["exp_claim"]
                p_big = {"低风险": 0.01, "中风险": 0.03, "高风险": 0.15}[r["rtype"]]
                if G.random() < p_big:  # 灾难性大额医疗事件（惠民保的主要赔付来源）
                    shock = float(G.uniform(20000, 200000))
                else:
                    shock = max(0.0, G.gamma(shape=2.0, scale=base / 2))
                payout = max(0.0, shock - 15000) * 0.7 * (kappa if r["rtype"] == "高风险" else 1.0)
                claim = payout
                claims.append(payout)
            history.append(
                dict(period=t + 1, premium=premium, enroll=en, claim=claim, kappa=kappa, **r)
            )
        n_en = sum(enrolled.values())
        avg = float(np.mean(claims)) if claims else premium
        target = min(avg * loading, premium * 1.8)  # 年度涨价幅度上限
        premium = max(80.0, 0.6 * premium + 0.4 * target)  # 价格粘性平滑
        print(f"    [{desc}] T{t + 1}: 参保 {n_en}/{len(residents)}, 下期保费 {premium:.0f}", flush=True)
    return pd.DataFrame(history)


def exp22_death_spiral(out: Path, rep: Report) -> None:
    rep.h2("实验 2.2 哈佛 PPO 式死亡螺旋多期动态（历史校准）")
    res = make_residents(60, mix=(0.5, 0.3, 0.2), seed=23)
    df = run_market(res, T=8, pi0=200.0, desc="死亡螺旋")
    save_df(df, out / "exp22_death_spiral.csv")
    traj = df.groupby("period").agg(参保率=("enroll", "mean"), 保费=("premium", "first"))
    en = df[df.enroll]
    pool_hr = en.groupby("period").apply(
        lambda s: (s.rtype == "高风险").mean(), include_groups=False
    )
    pop_hr = float((df.rtype == "高风险").mean())
    traj["池中高风险占比"] = pool_hr
    spiral = (traj["保费"].iloc[-1] > traj["保费"].iloc[0] * 1.5) and (
        pool_hr.mean() > 2 * pop_hr
    )
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax2 = ax.twinx()
    ax.plot(traj.index, traj["参保率"] * 100, "o-", color="#1f77b4", label="参保率(%)")
    ax2.plot(traj.index, traj["保费"], "s--", color="#d62728", label="保费(元)")
    ax.set_xlabel("期（年）")
    ax.set_ylabel("参保率（%）")
    ax2.set_ylabel("保费（元）")
    ax.set_title("死亡螺旋：健康人退保 → 池子恶化 → 保费飙升 → 进一步退保")
    save_fig(fig, out / "fig22_spiral.png")
    rep.fig(Path("fig22_spiral.png"), "图2.2 死亡螺旋轨迹（对标哈佛 PPO 1992-1997）")
    rep.table(
        ["期", "参保率", "保费(元)", "池中高风险占比"],
        [[t, f"{r['参保率']:.0%}", f"{r['保费']:.0f}", f"{r['池中高风险占比']:.0%}"] for t, r in traj.iterrows()],
    )
    rep.p(f"（人群高风险基准占比 {pop_hr:.0%}）")
    rep.verdict(
        spiral,
        f"保费 {traj['保费'].iloc[0]:.0f}→{traj['保费'].iloc[-1]:.0f} 元（×{traj['保费'].iloc[-1]/traj['保费'].iloc[0]:.1f}，"
        f"对标哈佛PPO约×5）；参保池高风险占比均值 {pool_hr.mean():.0%}，达人群基准 {pop_hr:.0%} 的 {pool_hr.mean()/pop_hr:.1f} 倍，"
        "逆向选择自我强化的死亡螺旋机制复现",
    )


# ================================================================ What-if 1
def whatif1_kappa(out: Path, rep: Report) -> None:
    rep.h2("What-if 1：既往症可保可赔的生死临界线——κ=100% vs κ=50%")
    results = {}
    for kappa in [1.0, 0.5]:
        res = make_residents(60, mix=(0.5, 0.3, 0.2), seed=31)
        df = run_market(res, T=5, pi0=150.0, kappa=kappa, desc=f"κ={kappa:.0%}")
        results[kappa] = df
        save_df(df, out / f"whatif1_kappa{int(kappa * 100)}.csv")
    rep.table(
        ["κ", "首年参保率", "第5年参保率", "第5年保费", "既往症患者5年人均获赔", "是否崩盘(参保率<25%)"],
        [
            [
                f"{k:.0%}",
                f"{d[d.period == 1].enroll.mean():.0%}",
                f"{d[d.period == 5].enroll.mean():.0%}",
                f"{d[d.period == 5].premium.iloc[0]:.0f}",
                f"{d[d.rtype == '高风险'].claim.sum() / max((d[d.rtype == '高风险'].id.nunique()), 1):.0f}",
                "是" if d[d.period == 5].enroll.mean() < 0.25 else "否",
            ]
            for k, d in results.items()
        ],
    )
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for k, d in results.items():
        traj = d.groupby("period").enroll.mean()
        ax.plot(traj.index, traj.values * 100, "o-", label=f"κ={k:.0%}")
    ax.axhline(25, ls=":", color="gray")
    ax.set_xlabel("期（年）")
    ax.set_ylabel("参保率（%）")
    ax.set_title("既往症折算比例与惠民保存续：反直觉假说的检验")
    ax.legend()
    save_fig(fig, out / "fig_whatif1.png")
    rep.fig(Path("fig_whatif1.png"), "图2.3 不同 κ 下的参保率轨迹")
    rep.p(
        "**解读**：若无条件同赔（κ=100%）导致池子快速恶化崩盘，则'适度折算（κ=50%）换取产品长期存续'"
        "可能对既往症群体反而更有利——因为崩盘后他们连部分保障也失去。HTE 关键量：高风险组 5 年人均累计获赔。"
    )


# ================================================================ main
EXPS = {"exp21": exp21_single_crossing, "exp22": exp22_death_spiral, "whatif1": whatif1_kappa}


def main() -> None:
    setup_cjk()
    only = sys.argv[1] if len(sys.argv) > 1 else None
    out = new_run_dir("p02")
    print(f"[P02] 输出目录: {out}", flush=True)
    rep = Report("P02 逆向选择死亡螺旋与普惠商保（惠民保）：仿真结果")
    rep.p(f"LLM 后端：{CLIENT.model}；运行目录：`{out}`")
    for name, fn in EXPS.items():
        if only and name != only:
            continue
        fn(out, rep)
        print(f"[P02] {name} 完成 {CLIENT.stats}", flush=True)
    rep.h2("方法边界声明")
    rep.p(
        "LLM 的风险/损失厌恶常弱于真实人类（Ross et al., 2024），死亡螺旋可能比现实更早更陡；"
        "模拟参保率与拐点仅用于产品设计漏洞预筛与方案排序，精算定价须依托真实理赔数据。"
    )
    rep.write(out / "report.md")
    print(f"[P02] 报告: {out / 'report.md'}  stats={CLIENT.stats}")


if __name__ == "__main__":
    main()
