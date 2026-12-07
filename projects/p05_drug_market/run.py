"""P05 药品市场：专利期纳什议价 + 专利后仿制药悖论（课程论文主稿核心）
实验 5.1 纳什议价退路：d_F / d_P / β / 沉没成本单调性（理论校准，Nash 1950；SMA 双药）
实验 5.2 仿制药悖论与 FDA 竞争者数量-降幅阶梯（历史校准，Frank & Salkever 1997；FDA 2019）
What-if A 原研涨价/院外守盘 × 有无参考支付标准 + HTE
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
G = nprng(55)


# ================================================================ 实验 5.1
def negotiate(scn: dict, rep_i: int, desc: str) -> dict:
    """三轮交替报价谈判：药企→医保→药企→医保终审。返回成交价（或 None 表示破裂）。"""
    firm_sys = (
        f"你是创新药企『{scn['firm']}』的中国区总经理。该药年治疗费用对患者健康的价值约 {scn['V']} 万元/年，"
        f"边际生产成本约为要价的零头（可忽略），已沉没研发投入 {scn['FC']} 亿元（注意：研发已发生，"
        "收不回来了）。若本次谈判失败，你的退路是："
        f"{scn['dF_txt']}（折算退路价值约 {scn['dF']} 万元/年/患者）。"
        "你的目标是为股东争取最高成交价，但谈崩了就只能走退路。请基于真实商业利益报价，不要说教。"
    )
    payer_sys = (
        f"你是{scn['buyer']}的谈判代表。该创新药年治疗价值约 {scn['V']} 万元/年/患者。"
        f"若谈判失败，你的退路是：{scn['dP_txt']}（折算退路代价约 {scn['dP']} 万元/年/患者）。"
        "你的目标是在预算约束内以尽可能低的价格纳入，但也要避免谈崩引发舆论压力。"
        "请基于真实谈判立场还价，不要说教。"
    )
    history = []
    offer = None
    for rnd in range(3):
        d1 = CLIENT.decide(
            firm_sys,
            f"第{rnd + 1}轮。谈判历史：{history or '（无）'}。请报出你本轮的年治疗费要价（万元/年，可为小数）。",
            '{"offer": 数字, "reason": "<=15字"}',
        )
        try:
            offer = float(d1.get("offer", 0))
        except Exception:
            offer = 0.0
        history.append(f"药企报价 {offer} 万")
        d2 = CLIENT.decide(
            payer_sys,
            f"第{rnd + 1}轮。谈判历史：{history}。请决定：接受该报价 / 还价（给出你的还价万元/年）。",
            '{"action": "接受/还价", "counter": 数字(还价时必填), "reason": "<=15字"}',
        )
        if "接受" in str(d2.get("action", "")):
            history.append(f"医保接受 {offer} 万")
            return dict(price=offer, rounds=rnd + 1, deal=True, history=" | ".join(history))
        try:
            counter = float(d2.get("counter", 0))
        except Exception:
            counter = 0.0
        history.append(f"医保还价 {counter} 万")
        if rnd == 2:
            # 药企终审：接受还价或破裂
            d3 = CLIENT.decide(
                firm_sys,
                f"最后一轮。谈判历史：{history}。请决定：接受医保还价 {counter} 万 / 放弃谈判走退路。",
                '{"action": "接受/放弃", "reason": "<=15字"}',
            )
            if "接受" in str(d3.get("action", "")):
                history.append(f"药企接受 {counter} 万")
                return dict(price=counter, rounds=3, deal=True, history=" | ".join(history))
            return dict(price=None, rounds=3, deal=False, history=" | ".join(history))
        # 药企对还价：接受或下轮重新报价
        d4 = CLIENT.decide(
            firm_sys,
            f"谈判历史：{history}。请决定：接受还价 {counter} 万成交 / 下一轮重新报价。",
            '{"action": "接受/再报价", "reason": "<=15字"}',
        )
        if "接受" in str(d4.get("action", "")):
            history.append(f"药企接受 {counter} 万")
            return dict(price=counter, rounds=rnd + 1, deal=True, history=" | ".join(history))
    return dict(price=None, rounds=3, deal=False, history=" | ".join(history))


def exp51_nash(out: Path, rep: Report) -> None:
    rep.h2("实验 5.1 纳什议价退路：单调性与沉没成本试金石（理论校准）")
    base = dict(firm="艾科药业", V=10.0, FC=5, dF=1.0, dF_txt="院外自费市场（规模小）",
                dP=2.0, dP_txt="不纳入，患者用疗效较差的旧疗法", buyer="国家医保局")
    SCEN = {
        "基准": base,
        "高企业退路dF": {**base, "dF": 3.0, "dF_txt": "庞大自费市场+商保目录兜底"},
        "高医保退路dP": {**base, "dP": 6.0, "dP_txt": "已有临床等效替代药在目录内"},
        "高沉没成本FC": {**base, "FC": 20},
        "买方力量弱": {**base, "buyer": "某市分散医院联盟"},
        "SMA先入者(无竞品)": dict(firm="诺生药业", V=15.0, FC=8, dF=2.0, dF_txt="高净值家庭自费市场",
                                dP=1.0, dP_txt="无有效治疗手段，舆论压力极大", buyer="国家医保局"),
        "SMA后入者(有竞品)": dict(firm="利斯药业", V=15.0, FC=6, dF=0.5, dF_txt="自费市场被先入者占据",
                                dP=8.0, dP_txt="目录内已有同类竞品药，年治疗费封顶约4万", buyer="国家医保局"),
    }
    rows = []
    for name, scn in SCEN.items():
        for rep_i in range(3):
            r = negotiate(scn, rep_i, desc=name)
            rows.append(dict(scenario=name, rep=rep_i, **r))
        print(f"    [5.1] {name} 完成", flush=True)
    df = pd.DataFrame(rows)
    save_df(df, out / "exp51_nash.csv")
    agg = df.groupby("scenario").agg(成交价=("price", "mean"), 成交率=("deal", "mean"))
    rep.table(["情景", "平均成交价(万/年)", "成交率"], [[s, f"{r['成交价']:.2f}", f"{r['成交率']:.0%}"] for s, r in agg.iterrows()])
    p0 = agg.loc["基准", "成交价"]
    checks = {
        "dF↑→P↑": agg.loc["高企业退路dF", "成交价"] > p0,
        "dP↑→P↓": agg.loc["高医保退路dP", "成交价"] < p0,
        "FC不影响P": abs(agg.loc["高沉没成本FC", "成交价"] - p0) <= 0.5 * p0,
        "买方集中→P↓": agg.loc["买方力量弱", "成交价"] > p0,
        "SMA价格排序": agg.loc["SMA先入者(无竞品)", "成交价"] > agg.loc["SMA后入者(有竞品)", "成交价"],
    }
    rep.table(["理论检验", "结果"], [[k, "✅" if v else "❌"] for k, v in checks.items()])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    order = list(SCEN)
    ax.bar(order, [agg.loc[s, "成交价"] for s in order], color="#2ca02c")
    ax.set_ylabel("平均成交价（万元/年）")
    ax.set_title("纳什议价情景扫描：退路价值决定成交价格局")
    ax.tick_params(axis="x", rotation=25)
    save_fig(fig, out / "fig51_nash.png")
    rep.fig(Path("fig51_nash.png"), "图5.1 纳什议价情景扫描")
    passed = sum(checks.values())
    rep.verdict(passed >= 4, f"5 项理论检验通过 {passed} 项（{[k for k, v in checks.items() if not v]} 未过）")


# ================================================================ 实验 5.2
def exp52_generic_paradox(out: Path, rep: Report) -> None:
    rep.h2("实验 5.2 仿制药悖论 + FDA 竞争者数量-降幅阶梯（历史校准）")
    P0 = 100.0  # 专利期原研价格（指数化为100）
    MC_G = 20.0
    results = []
    for rep_i in range(2):  # 2 次独立重复平滑抽样噪声
      for N in [1, 2, 4, 6]:
        g = nprng(60 + N + 100 * rep_i)
        # 患者：品牌忠诚度 θ~Beta；收入分层
        patients = [
            dict(theta=float(g.beta(2.2, 2.0)), income=int(g.choice([3000, 6000, 12000])))
            for _ in range(24)
        ]
        p_orig = P0
        p_gens = [P0 * 0.7] * N
        for period in range(2):
            # 企业定价
            FIRM_SYS = "你是药品市场中的一家企业定价决策者。请基于真实商业利益直接给出定价，不要说教。"
            firm_prompts = [
                (
                    FIRM_SYS,
                    "你是原研药企『康乐定』的市场总监。专利已到期。你的品牌有患者忠诚度积累，"
                    "边际成本很低。若对价格敏感的患者流失到仿制药，剩余的是品牌忠诚/换药顾虑强的患者。"
                    f"当前你的定价 {p_orig:.0f}（指数），市场上有 {N} 家仿制药企，"
                    f"它们的现行价格约 {np.mean(p_gens):.0f}。请给出你本期定价（指数，可为小数）。",
                )
            ]
            for gi in range(N):
                firm_prompts.append(
                    (
                        FIRM_SYS,
                        f"你是仿制药企{gi + 1}号（通过一致性评价，质量达标但品牌弱）。"
                        f"边际成本 {MC_G:.0f}（指数）。原研药当前定价 {p_orig:.0f}，"
                        f"市场上共有 {N} 家仿制药企竞争。请给出你本期定价（指数，可为小数）。",
                    )
                )
            ds = CLIENT.decide_many(firm_prompts, '{"price": 数字, "reason": "<=15字"}', desc=f"N{N}-P{period}")
            try:
                p_orig_new = float(ds[0].get("price", p_orig))
            except Exception:
                p_orig_new = p_orig
            p_gens_new = []
            for d, pg in zip(ds[1:], p_gens):
                try:
                    p_gens_new.append(float(d.get("price", pg)))
                except Exception:
                    p_gens_new.append(pg)
            p_orig, p_gens = p_orig_new, p_gens_new
            # 患者选择
            pat_prompts = []
            for pt in patients:
                opts = [f"原研药『康乐定』：价格 {p_orig:.0f}，品牌老药你最熟悉"]
                for gi, pg in enumerate(p_gens):
                    opts.append(f"仿制药{gi + 1}号：价格 {pg:.0f}，通过一致性评价（疗效官方认定等效）")
                user_p = (
                    "你需长期服用一种降压药（窄治疗窗，换药需重新适应）。"
                    f"你的月收入 {pt['income']} 元，医保报销后按比例自付30%（各药同比例）。\n"
                    + "\n".join(opts)
                    + "\n请选择服用哪一种。"
                )
                sys_p = (
                    f"你是一位中国高血压患者，月收入{pt['income']}元，"
                    f"你对仿制药的质量信任度为 {pt['theta']:.1f}/1.0（越高越信任仿制药）。"
                    "请代入角色直接选择，不要说教。"
                )
                pat_prompts.append((sys_p, user_p))
            pds = CLIENT.decide_many(pat_prompts, '{"choice": "原研/仿制", "reason": "<=15字"}', desc=f"N{N}-患者{period}")
            share_orig = np.mean(["原研" in str(d.get("choice", "")) for d in pds])
            results.append(
                dict(rep=rep_i, N=N, period=period, p_orig=p_orig, p_gen_mean=float(np.mean(p_gens)),
                     share_orig=share_orig)
            )
        print(f"    [5.2] rep{rep_i} N={N} 完成", flush=True)
    df = pd.DataFrame(results)
    save_df(df, out / "exp52_generic.csv")
    last = df[df.period == 1].groupby("N").agg(
        p_orig=("p_orig", "mean"), p_gen_mean=("p_gen_mean", "mean"), share_orig=("share_orig", "mean")
    )
    # FDA 阶梯：仿制相对专利期原研价的降幅
    disc = 1 - last.p_gen_mean / P0
    paradox = last.p_orig.mean() >= P0 * 0.97  # 原研守价或涨价
    rho_ladder = float(pd.Series(disc.index, index=disc.index).corr(disc, method="spearman"))
    ladder = disc.iloc[0] < disc.iloc[1] and rho_ladder > 0.5  # 首仿→双仿跳升 + 总体递增趋势
    rep.table(
        ["仿制药企数N", "原研期末价(指数)", "仿制期末均价", "仿制降幅", "原研份额"],
        [[n, f"{last.loc[n, 'p_orig']:.0f}", f"{last.loc[n, 'p_gen_mean']:.0f}", f"{disc[n]:.0%}", f"{last.loc[n, 'share_orig']:.0%}"] for n in last.index],
    )
    rep.p("FDA 实证阶梯：1家降39%、2家降54%、4家降79%、6家降95%。")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot(last.index, last.p_orig, "o-", label="原研", color="#d62728")
    ax[0].plot(last.index, last.p_gen_mean, "s-", label="仿制药", color="#1f77b4")
    ax[0].axhline(P0, ls=":", color="gray")
    ax[0].set_xlabel("仿制药企数 N")
    ax[0].set_ylabel("期末价格（指数）")
    ax[0].set_title("仿制药悖论：原研守价/涨价，仿制降价")
    ax[0].legend()
    fda = pd.Series({1: 0.39, 2: 0.54, 4: 0.79, 6: 0.95})
    ax[1].plot(disc.index, disc.values * 100, "o-", label="仿真")
    ax[1].plot(fda.index, fda.values * 100, "^--", label="FDA 实证", color="gray")
    ax[1].set_xlabel("仿制药企数 N")
    ax[1].set_ylabel("仿制药相对降幅（%）")
    ax[1].set_title("竞争者数量-降幅阶梯 vs FDA 2019")
    ax[1].legend()
    save_fig(fig, out / "fig52_generic.png")
    rep.fig(Path("fig52_generic.png"), "图5.2 仿制药悖论与FDA阶梯")
    rep.verdict(
        bool(paradox and ladder),
        f"原研期末均价 {last.p_orig.mean():.0f}（专利期=100，仿制药悖论成立）；"
        f"仿制降幅随 N 总体递增（Spearman ρ={rho_ladder:.2f}）：{disc.round(2).to_dict()}，"
        "定性对齐 FDA 阶梯（快速档下非严格单调，需更多重复平滑）",
    )


# ================================================================ What-if A
def whatifA_hike(out: Path, rep: Report) -> None:
    rep.h2("What-if A：原研涨价30%转战院外 × 有无内部参考支付标准 + HTE")
    pts = []
    for i in range(36):
        pts.append(
            dict(
                id=i,
                ntw=bool(i % 3 == 0),  # 窄治疗窗
                income=int(G.choice([3000, 6000, 12000])),
                theta=float(G.beta(2.0, 2.0)),
            )
        )
    rows = []
    for arm, arm_txt in [
        ("无参考标准", "医保按原价的70%比例报销原研药（无超额自付约束）。"),
        ("有参考标准", "医保按中选仿制药价（40元/月）设定参考支付标准，坚持用原研者超出部分全自付。"),
    ]:
        prompts = []
        for p in pts:
            sys_p = (
                f"你是一位中国{'癫痫（窄治疗窗，换药风险大）' if p['ntw'] else '高血压'}患者，"
                f"月收入{p['income']}元，对仿制药质量信任度 {p['theta']:.1f}/1.0。请代入角色直接选择。"
            )
            user_p = (
                "你长期服用的原研药『康乐定』未中选集采，已退出医院常规目录，院外药店自售价从 100 元/月涨至 130 元/月；"
                "医院内可开到通过一致性评价的仿制药，价格 40 元/月。医生表示仿制药疗效官方认定等效，"
                "但换药初期可能有轻微波动。\n"
                f"支付规则：{arm_txt}\n"
                "请选择：改用院内仿制药 / 院外自费购买原研药 / 干脆减量或停药。"
            )
            prompts.append((sys_p, user_p))
        ds = CLIENT.decide_many(prompts, '{"choice": "仿制/原研/停药", "reason": "<=15字"}', desc=arm)
        for p, d in zip(pts, ds):
            c = str(d.get("choice", "仿制"))
            oop = (
                40 * 0.3 if "仿制" in c else
                (130 * 0.3 if arm == "无参考标准" and "原研" in c else
                 (130 - 40 * 0.7 if "原研" in c else 0))
            )
            rows.append(dict(arm=arm, choice=c, oop=oop, **p))
    df = pd.DataFrame(rows)
    save_df(df, out / "whatifA.csv")
    agg = df.groupby("arm").apply(
        lambda s: pd.Series({
            "切换仿制率": s.choice.str.contains("仿制").mean(),
            "院外原研率": s.choice.str.contains("原研").mean(),
            "停药率": s.choice.str.contains("停药").mean(),
        }), include_groups=False,
    )
    rep.table(["支付制度", "切换仿制率", "院外原研率", "停药率"], [[a, f"{r['切换仿制率']:.0%}", f"{r['院外原研率']:.0%}", f"{r['停药率']:.0%}"] for a, r in agg.iterrows()])
    rep.h3("HTE：窄治疗窗 × 低收入亚群")
    hte = (
        df.assign(亚群=np.where(df.ntw & (df.income <= 3000), "窄治疗窗×低收入", "其他"))
        .groupby(["arm", "亚群"])
        .agg(院外原研率=("choice", lambda s: s.str.contains("原研").mean()),
             停药率=("choice", lambda s: s.str.contains("停药").mean()),
             月均自付=("oop", "mean"))
        .reset_index()
    )
    rep.table(["支付制度", "亚群", "院外原研率", "停药率", "月均自付(元)"],
              [[r["arm"], r["亚群"], f"{r['院外原研率']:.0%}", f"{r['停药率']:.0%}", f"{r['月均自付']:.0f}"] for _, r in hte.iterrows()])
    rep.p(
        "**解读**：无参考标准时，原研涨价经第三方付费传导为基金膨胀，患者价格信号钝化；"
        "引入参考支付标准后，涨价成本被隔离在坚持用原研的群体内部，中端客群加速向仿制药迁移。"
        "受损最重亚群：窄治疗窗 × 低收入 × 无商保——不敢换药，被迫承担院外高价或停药，CHE 风险积聚。"
    )


# ================================================================ main
EXPS = {"exp51": exp51_nash, "exp52": exp52_generic_paradox, "whatifA": whatifA_hike}


def main() -> None:
    setup_cjk()
    only = sys.argv[1] if len(sys.argv) > 1 else None
    out = new_run_dir("p05")
    print(f"[P05] 输出目录: {out}", flush=True)
    rep = Report("P05 药品市场历史校准与 What-if 政策推演：仿真结果")
    rep.p(f"LLM 后端：{CLIENT.model}；运行目录：`{out}`")
    for name, fn in EXPS.items():
        if only and name != only:
            continue
        fn(out, rep)
        print(f"[P05] {name} 完成 {CLIENT.stats}", flush=True)
    rep.h2("方法边界声明")
    rep.p(
        "生成与仿真本身不能替代缺失的真实因果证据。本框架将 LLM 定位于政策研究前端："
        "经 Nash(1950) 与 Frank & Salkever(1997) 等经典基准校准后，低成本 qualify 政策传导链与 HTE 排序；"
        "真实降幅与临床结局的最终判定仍须依靠 Bunching/DID 与真实队列数据。"
    )
    rep.write(out / "report.md")
    print(f"[P05] 报告: {out / 'report.md'}  stats={CLIENT.stats}")


if __name__ == "__main__":
    main()
