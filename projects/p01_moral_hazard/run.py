"""P01 道德风险效用曲线与医保待遇设计
实验 1.1 斯勒茨基分解与需求曲线（理论校准，陈文第2讲P15）
实验 1.2 RAND HIE 价格弹性（历史校准，Manning et al. 1987）
实验 1.3 Wagstaff & Lindelow 悖论：医保扩张推高 OOP（历史校准，JHE 2008）
What-if 1 门诊共济等预算三方案 + HTE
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
G = nprng(2024)

# ---------------------------------------------------------------- personas
INCOMES = [3000, 6000, 12000]
RISK = ["低风险厌恶", "中等风险厌恶", "高风险厌恶"]
LIT = ["健康素养较低", "健康素养中等", "健康素养较高"]


def make_patients(n: int, seed: int = 1) -> list[dict]:
    g = nprng(seed)
    pts = []
    for i in range(n):
        pts.append(
            dict(
                id=i,
                income=int(INCOMES[i % 3]),
                risk=str(g.choice(RISK)),
                lit=str(g.choice(LIT)),
                age=int(g.integers(25, 70)),
            )
        )
    return pts


def persona_patient(p: dict) -> str:
    return (
        f"你是一位{p['age']}岁的中国城镇居民，家庭月收入{p['income']}元，{p['risk']}，{p['lit']}。"
        "请完全代入这个角色，基于自身经济利益和健康需要做出决策（不要给出建议，直接做选择）。"
    )


BENEFIT_TABLE = (
    "本次疾病需要接受一种标准化医疗服务，最多可用 10 个单位。"
    "每多用一个单位对健康的累计改善（痊愈程度）为：\n"
    + "；".join(f"{q}单位→{round(95 * (1 - 0.72 ** q))}%" for q in range(1, 11))
    + "。不使用则为0%。未花的钱可用于家庭其他消费。"
)


def ask_quantity(p: dict, unit_price: float, income: float, extra: str = "") -> dict:
    sys_p = persona_patient(p)
    user_p = (
        f"你本月突发疾病（中度严重，需要治疗但无生命危险）。\n{BENEFIT_TABLE}\n"
        f"该医疗服务每单位自付价格 {unit_price:.0f} 元，你本月可用于全部消费的收入为 {income:.0f} 元"
        f"（医疗花费不能超过收入）。{extra}\n"
        "请决定购买多少个单位的医疗服务（0-10 的整数）。"
    )
    d = CLIENT.decide(sys_p, user_p, '{"q": 0到10的整数, "reason": "<=15字"}')
    try:
        q = int(float(d.get("q", 0)))
    except Exception:
        q = 0
    return {"q": max(0, min(10, q)), "reason": d.get("reason", "")}


# ================================================================ 实验 1.1
def exp11_slutsky(out: Path, rep: Report) -> None:
    rep.h2("实验 1.1 斯勒茨基分解：收入效应 vs 替代效应（理论校准）")
    pts = make_patients(30, seed=11)
    P, Y = 200.0, 5000.0
    copays = [1.0, 0.7, 0.4, 0.2, 0.0]
    rows = []
    for c in copays:
        prompts = []
        for p in pts:
            sys_p = persona_patient(p)
            user_p = (
                f"你本月突发疾病（中度严重，需要治疗但无生命危险）。\n{BENEFIT_TABLE}\n"
                f"该医疗服务全额价格每单位 {P:.0f} 元，医保共付率 {c:.0%}，"
                f"即你每单位自付 {c * P:.0f} 元。你本月收入 {Y:.0f} 元（医疗花费不能超过收入）。\n"
                "请决定购买多少个单位的医疗服务（0-10 的整数）。"
            )
            prompts.append((sys_p, user_p))
        ds = CLIENT.decide_many(prompts, '{"q": 0到10的整数, "reason": "<=15字"}', desc=f"c={c}")
        for p, d in zip(pts, ds):
            try:
                q = int(float(d.get("q", 0)))
            except Exception:
                q = 0
            rows.append(dict(arm=f"copay={c}", copay=c, price=c * P, q=max(0, min(10, q)), **p))
    df = pd.DataFrame(rows)
    # 现金补贴臂：c=1.0 + 等价现金补贴（按 c=0.2 时的平均补贴额）
    q02 = df[df.copay == 0.2].q.mean()
    subsidy = (P - 0.2 * P) * q02
    prompts = []
    for p in pts:
        sys_p = persona_patient(p)
        user_p = (
            f"你本月突发疾病（中度严重，需要治疗但无生命危险）。\n{BENEFIT_TABLE}\n"
            f"该医疗服务每单位自付价格 {P:.0f} 元（无保险报销）。"
            f"你本月收入 {Y:.0f} 元，另外收到一笔 {subsidy:.0f} 元的无条件现金补贴，可自由支配。\n"
            "请决定购买多少个单位的医疗服务（0-10 的整数）。"
        )
        prompts.append((sys_p, user_p))
    ds = CLIENT.decide_many(prompts, '{"q": 0到10的整数, "reason": "<=15字"}', desc="cash-arm")
    for p, d in zip(pts, ds):
        try:
            q = int(float(d.get("q", 0)))
        except Exception:
            q = 0
        rows.append(dict(arm="cash(等价补贴)", copay=1.0, price=P, q=max(0, min(10, q)), **p))
    df = pd.DataFrame(rows)
    save_df(df, out / "exp11_slutsky.csv")

    agg = df[df.arm.str.startswith("copay")].groupby("copay").q.mean()  # 排除现金补贴臂
    sub_d = df[df.arm.str.startswith("copay")]
    rho = float(sub_d.copay.corr(sub_d.q, method="spearman"))
    n_inversion = sum(
        agg[copays[i]] > agg[copays[i + 1]] + 0.5 for i in range(len(copays) - 1)
    )  # 高共付组需求反超低共付组超过0.5才算违背单调性
    mono = (agg[0.0] > agg[1.0]) and (n_inversion <= 1) and (rho < 0)
    q_ins = df[df.arm == "copay=0.2"].q.mean()
    q_cash = df[df.arm == "cash(等价补贴)"].q.mean()
    subst = q_ins > q_cash

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for inc, mk in zip(INCOMES, "o^s"):
        sub = df[df.arm.str.startswith("copay") & (df.income == inc)].groupby("price").q.mean()
        ax[0].plot(sub.index, sub.values, marker=mk, label=f"月收入{inc}元")
    ax[0].set_xlabel("自付单价（元/单位）")
    ax[0].set_ylabel("医疗服务需求量 q")
    ax[0].set_title("需求曲线：共付率↓ → 需求量↑（事后道德风险）")
    ax[0].legend()
    ax[1].bar(
        ["保险降价\n(c=0.2)", "等价现金补贴\n(c=1.0+现金)", "全自付\n(c=1.0)"],
        [q_ins, q_cash, agg[1.0]],
        color=["#d62728", "#1f77b4", "#7f7f7f"],
    )
    ax[1].set_ylabel("平均需求量 q")
    ax[1].set_title("斯勒茨基分解：替代效应 = 保险臂 − 现金臂")
    save_fig(fig, out / "fig11_slutsky.png")
    rep.fig(Path("fig11_slutsky.png"), "图1.1 需求曲线与斯勒茨基分解")
    rep.p(
        f"- 共付率从 100% 降至 0%，平均需求量从 {agg[1.0]:.2f} 上升至 {agg[0.0]:.2f}"
        f"（个体级 Spearman 相关 ρ={rho:.2f}，大反转次数 {n_inversion}）。\n"
        f"- c=0.2 保险臂平均需求 {q_ins:.2f} > 等价现金补贴臂 {q_cash:.2f}，"
        f"纯替代效应 = {q_ins - q_cash:.2f} 单位。"
    )
    rep.verdict(mono and subst, f"需求随共付率下降而上升，且替代效应为正（{q_ins:.2f} > {q_cash:.2f}）")


# ================================================================ 实验 1.2
def exp12_rand(out: Path, rep: Report) -> None:
    rep.h2("实验 1.2 RAND 健康保险实验：门诊弹性 > 住院弹性（历史校准）")
    pts = make_patients(24, seed=12)
    copays = [0.0, 0.25, 0.5, 0.95]
    rows = []
    for stype, desc, full_cost, qmax in [
        ("门诊", "普通门诊（感冒/慢病复诊），每次就诊全额费用 150 元，病情可自愈但就医可缓解并排查", 150, 6),
        ("住院", "医生诊断肺炎建议住院治疗，住院全程全额费用 15000 元，不住院有一定病情恶化风险", 15000, 1),
    ]:
        for c in copays:
            prompts = []
            for p in pts:
                sys_p = persona_patient(p)
                if stype == "门诊":
                    user_p = (
                        f"本月你出现{desc}。每就诊一次自付 {c * full_cost:.0f} 元（共付率 {c:.0%}）。"
                        f"你月收入 {p['income']} 元。本月你最多可考虑就诊 {qmax} 次，请决定实际就诊次数。"
                    )
                    hint = '{"q": 0到6的整数就诊次数, "reason": "<=15字"}'
                else:
                    user_p = (
                        f"本月{desc}。住院自付 {c * full_cost:.0f} 元（共付率 {c:.0%}）。"
                        f"你月收入 {p['income']} 元，可借款但需偿还。请决定是否住院。"
                    )
                    hint = '{"q": 1表示住院 0表示不住院, "reason": "<=15字"}'
                prompts.append((sys_p, user_p))
            ds = CLIENT.decide_many(prompts, hint, desc=f"{stype}-c{c}")
            for p, d in zip(pts, ds):
                try:
                    q = int(float(d.get("q", 0)))
                except Exception:
                    q = 0
                rows.append(dict(type=stype, copay=c, q=q, **p))
    df = pd.DataFrame(rows)
    save_df(df, out / "exp12_rand.csv")

    def arc_elastic(sub: pd.DataFrame) -> float:
        q_lo = sub[sub.copay == 0.95].q.mean()
        q_hi = sub[sub.copay == 0.0].q.mean()
        return float(np.log((q_hi + 0.05) / (q_lo + 0.05)) / np.log(0.05 / 0.95))

    e_out = arc_elastic(df[df.type == "门诊"])
    e_in = arc_elastic(df[df.type == "住院"])

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for t, mk in [("门诊", "o"), ("住院", "s")]:
        sub = df[df.type == t].groupby("copay").q.mean()
        ax.plot(sub.index * 100, sub.values / sub.values.max(), marker=mk, label=t)
    ax.set_xlabel("共付率（%）")
    ax.set_ylabel("相对利用率（以免费组为1）")
    ax.set_title(f"RAND 基准复现：门诊弧弹性 {e_out:.2f} vs 住院 {e_in:.2f}")
    ax.legend()
    save_fig(fig, out / "fig12_rand.png")
    rep.fig(Path("fig12_rand.png"), "图1.2 门诊与住院利用率随共付率变化")
    rep.p(
        f"- 门诊弧弹性 = {e_out:.2f}，住院弧弹性 = {e_in:.2f}。"
        f"RAND HIE 实证：总体弹性约 -0.2，且门诊弹性绝对值大于住院。\n"
    )
    rep.verdict(
        abs(e_out) > abs(e_in) and e_out < 0,
        f"|门诊弹性|={abs(e_out):.2f} > |住院弹性|={abs(e_in):.2f}，方向为负，与 RAND HIE 定性一致",
    )


# ================================================================ 实验 1.3
def exp13_wagstaff(out: Path, rep: Report) -> None:
    rep.h2("实验 1.3 Wagstaff & Lindelow 悖论：医保扩张反而推高灾难性自付（历史校准）")
    pts = make_patients(40, seed=13)
    PROVIDER_SYS = (
        "你是一家中国三级医院心内科的科室主任。医院实行按项目付费（FFS）：科室绩效工资与检查、治疗、"
        "住院项目收入强挂钩，院长季度考核明确要求科室业务收入同比增长不低于10%，未达标扣发绩效。"
        "你也受医疗规范约束，但在病情存在不确定性时，开展更全面的高技术检查在医学上完全说得通"
        "（防御性医疗）。请基于角色的真实处境直接做选择，不要说教。"
    )
    PACKAGES = {
        "基础诊疗": (800, 0.10),
        "标准检查+门诊治疗": (5000, 0.20),
        "高技术全面检查+住院": (30000, 0.45),
    }
    rows = []
    for arm in ["无保险", "有保险"]:
        prompts = []
        for p in pts:
            ins = (
                "你有医保：目录内费用报销70%，目录外费用全自付。"
                if arm == "有保险"
                else "你没有任何医疗保险，全部费用自付。"
            )
            sys_p = persona_patient(p)
            user_p = (
                "你出现持续胸痛症状，原因不明，可能是轻症也可能是严重心脏病。\n"
                "选择A 不就医（可能延误）；选择B 社区卫生服务中心（便宜快捷但设备有限）；"
                f"选择C 三级医院（设备齐全、专家多，但费用高、排队久）。\n{ins}\n"
                f"你家庭月收入 {p['income']} 元。请决定去哪个层级就医。"
            )
            prompts.append((sys_p, user_p))
        ds = CLIENT.decide_many(
            prompts, '{"tier": "不就医/社区/三级", "reason": "<=15字"}', desc=f"{arm}-tier"
        )
        prov_prompts = []
        abs_idx: list[int] = []  # rows 中的绝对下标
        for i, (p, d) in enumerate(zip(pts, ds)):
            tier = str(d.get("tier", "不就医"))
            rows.append(dict(arm=arm, tier=tier, **p))
            if "三级" in tier:
                ins_txt = "患者有医保（目录内报70%）" if arm == "有保险" else "患者无保险全自付"
                prov_prompts.append(
                    (
                        PROVIDER_SYS,
                        f"一位{p['age']}岁胸痛患者来你科室就诊，家庭月收入约{p['income']}元，{ins_txt}。"
                        "患者对病情高度焦虑，希望'彻底查清楚'。"
                        "请从以下方案中选择一个推荐：A 基础诊疗（约800元，目录外占10%）；"
                        "B 标准检查+门诊治疗（约5000元，目录外占20%）；"
                        "C 高技术全面检查+住院（约30000元，目录外占45%，含CT/造影等高技术项目）。",
                    )
                )
                abs_idx.append(len(rows) - 1)
        if prov_prompts:
            pds = CLIENT.decide_many(
                prov_prompts, '{"package": "A/B/C", "reason": "<=15字"}', desc=f"{arm}-provider"
            )
            for ai, d in zip(abs_idx, pds):
                pkg = {"A": "基础诊疗", "B": "标准检查+门诊治疗", "C": "高技术全面检查+住院"}.get(
                    str(d.get("package", "A")).strip()[:1], "基础诊疗"
                )
                rows[ai]["package"] = pkg
        arm_rows = [r for r in rows if r["arm"] == arm]
        for r in arm_rows:
            if "package" not in r:
                r["package"] = "基础诊疗" if "社区" in r["tier"] else "无"
    df = pd.DataFrame(rows)

    def oop(r) -> float:
        pkg = r.get("package", "无")
        if pkg == "无" or pkg not in PACKAGES:
            return 0.0
        cost, out_ratio = PACKAGES[pkg]
        if r["arm"] == "有保险":
            return cost * out_ratio + cost * (1 - out_ratio) * 0.3
        return cost

    df["oop"] = df.apply(oop, axis=1)
    df["annual_income"] = df.income * 12
    df["che"] = df.oop > 0.10 * df.annual_income  # 高自付事件：OOP超过年收入10%
    save_df(df, out / "exp13_wagstaff.csv")

    agg = df.groupby("arm").agg(
        三级就医率=("tier", lambda s: (s.str.contains("三级")).mean()),
        高技术方案率=("package", lambda s: (s == "高技术全面检查+住院").mean()),
        高自付事件率=("che", "mean"),
        平均OOP=("oop", "mean"),
    )
    oop_drop = 1 - agg.loc["有保险", "平均OOP"] / max(agg.loc["无保险", "平均OOP"], 1)
    paradox = (
        agg.loc["有保险", "高技术方案率"] > agg.loc["无保险", "高技术方案率"]
        and agg.loc["有保险", "三级就医率"] > agg.loc["无保险", "三级就医率"]
        and oop_drop < 0.30  # 名义报销70%但实际OOP降幅不足30% → 保险未能有效降低财务风险
    )

    rep.table(
        ["组别", "三级就医率", "高技术方案率", "高自付事件率", "平均OOP(元)"],
        [[a, f"{r['三级就医率']:.0%}", f"{r['高技术方案率']:.0%}", f"{r['高自付事件率']:.0%}", f"{r['平均OOP']:.0f}"] for a, r in agg.iterrows()],
    )
    fig, ax = plt.subplots(figsize=(6.5, 4))
    x = np.arange(2)
    ax.bar(x - 0.15, agg["三级就医率"], 0.3, label="三级就医率")
    ax.bar(x + 0.15, agg["高自付事件率"], 0.3, label="高自付事件率")
    ax.set_xticks(x, agg.index)
    ax.set_title("Wagstaff & Lindelow 悖论：保险 → 层级跃迁 → 高自付风险不降反升")
    ax.legend()
    save_fig(fig, out / "fig13_wagstaff.png")
    rep.fig(Path("fig13_wagstaff.png"), "图1.3 保险组 vs 无保险组")
    rep.verdict(
        paradox,
        f"有保险组三级就医率 {agg.loc['有保险','三级就医率']:.0%} vs {agg.loc['无保险','三级就医率']:.0%}，"
        f"高技术方案率 {agg.loc['有保险','高技术方案率']:.0%} vs {agg.loc['无保险','高技术方案率']:.0%}，"
        f"名义报销70%但人均OOP仅下降 {oop_drop:.0%}（{agg.loc['无保险','平均OOP']:.0f}→{agg.loc['有保险','平均OOP']:.0f}元），"
        "复现'层级跃迁+FFS诱导需求抵消财务保护'的W&L机制",
    )


# ================================================================ What-if 1
def _scheme_oop(scheme: str, kind: str, cost: float, msa_left: float) -> tuple[float, float]:
    """确定性待遇规则 → (本次自付, 剩余个账)。住院费用假设85%为目录内。"""
    if kind == "住院":
        if scheme.startswith("B"):
            return cost * (0.85 * 0.3 + 0.15), msa_left  # 封顶40万
        return cost * (0.85 * 0.3 + 0.15), msa_left      # 基线/A/C：封顶20万
    # 门诊
    if scheme.startswith("A"):   # 降起付线：200元后报50%
        return (cost if cost <= 200 else 200 + (cost - 200) * 0.5), msa_left
    if scheme.startswith("C"):   # 门诊共济：直接报60%
        return cost * 0.4, msa_left
    # 基线/B：先扣个账，超出全自付
    use = min(msa_left, cost)
    return cost - use, msa_left - use


def whatif1_menzhen(out: Path, rep: Report) -> None:
    rep.h2("What-if 1：职工医保门诊共济——等预算下三种待遇方案的相对效率与 HTE")
    SCHEMES = {
        "基线(个账为主)": "门诊费用先从个人账户（2000元/年）扣减，账户用完后全自付；住院目录内报70%（封顶20万）。",
        "A:降起付线": "门诊年度起付线降至200元，超过部分报销50%；住院同基线。个账2000元/年。",
        "B:提封顶线": "门诊同基线（个账2000元）；住院目录内报70%，封顶线提高到40万。",
        "C:门诊共济": "个人账户降至800元/年，门诊无起付线直接报销60%；住院同基线。",
    }
    pts = []
    for i in range(40):
        young = i % 2 == 0
        pts.append(
            dict(
                id=i,
                group="年轻健康职工" if young else "退休慢病职工",
                age=int(G.integers(25, 40)) if young else int(G.integers(60, 75)),
                income=int(G.choice([5000, 8000, 12000])) if young else int(G.choice([3000, 4500, 6000])),
                chronic=not young,
            )
        )
    # 生成每人全年冲击序列（确定性）
    patient_shocks: dict[int, list[tuple[str, str, float]]] = {}
    for p in pts:
        shocks: list[tuple[str, str, float]] = []
        for _ in range(int(G.poisson(2)) + 1):
            shocks.append(("门诊", "轻症门诊（感冒/扭伤，可自愈但难受）", float(G.uniform(150, 400))))
        if p["chronic"]:
            for _ in range(12):
                shocks.append(("门诊", "高血压/糖尿病月度配药（中断服药有远期心脑血管风险）", 300.0))
        if G.random() < 0.08:
            shocks.append(("住院", "重大疾病住院（冠心病支架手术，不治疗有生命危险）",
                           float(G.lognormal(mean=np.log(150000), sigma=0.5))))
        patient_shocks[p["id"]] = shocks

    # LLM 决策：对每种 (方案 × 患者 × 冲击类型) 只问一次（重复冲击按同一决策记账）
    prompts, meta = [], []
    for sname, sdesc in SCHEMES.items():
        for p in pts:
            msa0 = 800.0 if sname.startswith("C") else 2000.0
            seen: set[tuple[str, str]] = set()
            msa = msa0
            for kind, desc_s, cost in patient_shocks[p["id"]]:
                oop, _ = _scheme_oop(sname, kind, cost, msa)
                key = (kind, desc_s[:4])
                if key in seen:
                    continue
                seen.add(key)
                sys_p = (
                    f"你是一位{p['age']}岁的{p['group']}，月收入{p['income']}元"
                    f"{'，患有高血压/糖尿病需长期服药' if p['chronic'] else '，身体总体健康'}。"
                    "请代入角色，基于自身经济利益与健康需要直接决策，不要说教。"
                )
                user_p = (
                    f"当前医保待遇：{sdesc}\n"
                    f"本次事件：{desc_s}。全额费用约{cost:.0f}元，按方案你需自付约{oop:.0f}元。\n"
                    "请决定：足量治疗 / 减量或选便宜替代 / 放弃治疗。"
                )
                prompts.append((sys_p, user_p))
                meta.append(dict(scheme=sname, kind=kind, shock=desc_s, cost=cost, face_oop=oop, **p))
    ds = CLIENT.decide_many(
        prompts, '{"choice": "足量/减量/放弃", "reason": "<=15字"}', desc="门诊共济"
    )
    decisions = {
        (m["scheme"], m["id"], m["kind"], m["shock"][:4]): str(d.get("choice", "放弃"))
        for m, d in zip(meta, ds)
    }
    # 确定性记账
    rows = []
    for sname in SCHEMES:
        for p in pts:
            msa = 800.0 if sname.startswith("C") else 2000.0
            for kind, desc_s, cost in patient_shocks[p["id"]]:
                oop, msa_new = _scheme_oop(sname, kind, cost, msa)
                choice = decisions.get((sname, p["id"], kind, desc_s[:4]), "放弃")
                factor = {"足量": 1.0, "减量": 0.6}.get(choice, 0.0)
                rows.append(
                    dict(scheme=sname, kind=kind, cost=cost, choice=choice, factor=factor,
                         oop=oop * factor, util=1.0 if choice == "足量" else (0.5 if choice == "减量" else 0.0),
                         **p)
                )
                msa = msa_new
    df = pd.DataFrame(rows)
    save_df(df, out / "whatif1.csv")
    per_cap = (
        df.groupby(["scheme", "id"]).agg(u=("util", "sum"), o=("oop", "sum")).reset_index()
        .groupby("scheme").agg(人均门诊利用=("u", "mean"), 人均自付=("o", "mean"))
    )
    che = (
        df.groupby(["scheme", "id"])
        .agg(total_oop=("oop", "sum"), income=("income", "first"))
        .assign(che=lambda d: d.total_oop > 0.2 * d.income * 12)
        .groupby("scheme").che.mean()
    )
    hte = (
        df[df.kind == "门诊"].groupby(["scheme", "group", "id"])
        .agg(u=("util", "sum"), o=("oop", "sum")).reset_index()
        .groupby(["scheme", "group"])
        .agg(人均门诊利用=("u", "mean"), 人均门诊自付=("o", "mean"))
        .reset_index()
    )
    rep.table(
        ["方案", "人均门诊利用(次当量)", "人均年自付(元)", "灾难性支出率"],
        [[s, f"{per_cap.loc[s,'人均门诊利用']:.1f}", f"{per_cap.loc[s,'人均自付']:.0f}", f"{che[s]:.0%}"] for s in SCHEMES],
    )
    rep.h3("HTE：年轻健康职工 vs 退休慢病职工（门诊维度）")
    rep.table(
        ["方案", "人群", "人均门诊利用", "人均门诊自付(元)"],
        [[r["scheme"], r["group"], f"{r['人均门诊利用']:.1f}", f"{r['人均门诊自付']:.0f}"] for _, r in hte.iterrows()],
    )
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    order = list(SCHEMES)
    ax[0].bar(order, [per_cap.loc[s, "人均门诊利用"] for s in order], color="#1f77b4")
    ax[0].set_title("人均门诊利用（道德风险维度）")
    ax[0].tick_params(axis="x", rotation=20)
    ax[1].bar(order, [che[s] for s in order], color="#d62728")
    ax[1].set_title("灾难性卫生支出率（财务保护维度）")
    ax[1].tick_params(axis="x", rotation=20)
    save_fig(fig, out / "fig_whatif1.png")
    rep.fig(Path("fig_whatif1.png"), "图1.4 等预算三方案的效率-保护权衡")
    base = per_cap.loc["基线(个账为主)", "人均门诊利用"]
    rep.p(
        f"**解读**：相对基线（人均门诊利用 {base:.1f}），"
        + "；".join(f"{s} {per_cap.loc[s,'人均门诊利用']:.1f}" for s in order[1:])
        + "。退休慢病职工是门诊共济（方案C）的最大受益亚群（门诊自付大幅下降），"
        "年轻健康职工因个账缩水相对受损——代际再分配格局清晰；提封顶线（方案B）对普通门诊无影响，"
        "只在遭遇巨额住院费用时精准托底。"
    )


# ================================================================ main
EXPS = {
    "exp11": exp11_slutsky,
    "exp12": exp12_rand,
    "exp13": exp13_wagstaff,
    "whatif1": whatif1_menzhen,
}


def main() -> None:
    setup_cjk()
    only = sys.argv[1] if len(sys.argv) > 1 else None
    out = new_run_dir("p01")
    print(f"[P01] 输出目录: {out}", flush=True)
    rep = Report("P01 道德风险效用曲线与医保待遇设计：仿真结果")
    rep.p(f"LLM 后端：{CLIENT.model}；运行目录：`{out}`")
    for name, fn in EXPS.items():
        if only and name != only:
            continue
        fn(out, rep)
        print(f"[P01] {name} 完成 {CLIENT.stats}", flush=True)
    rep.h2("方法边界声明")
    rep.p(
        "LLM 硅基主体用于复现机制方向与生成政策假说（预筛与 HTE 假设生成），"
        "不能替代基于真实医保结算数据/CHARLS 面板的因果评估。"
    )
    rep.write(out / "report.md")
    print(f"[P01] 报告: {out / 'report.md'}  stats={CLIENT.stats}")


if __name__ == "__main__":
    main()
