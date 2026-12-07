# health-econ-llm-sim

基于 LLM 多智能体的卫生经济学仿真平台：**先复现已知理论/历史实证（校准验证），再做 What-if 反事实政策推演与 HTE 异质性受益分析**。

对应五份仿真设计文档（`../仿真设计01–04.md`、`../LLM药品市场仿真设计.md`），覆盖：

| 模块 | 校准验证（复现已知） | What-if 推演 |
|---|---|---|
| `projects/p01_moral_hazard` 道德风险与医保待遇 | 斯勒茨基分解（收入 vs 替代效应）、RAND HIE 弹性（门诊 −0.20 > 住院 −0.06）、Wagstaff & Lindelow 悖论（名义报销70%但人均OOP仅降6%） | 门诊共济等预算三方案 + 代际 HTE |
| `projects/p02_adverse_selection` 逆向选择与惠民保 | RS 单交性质与混同均衡崩溃（低风险撇脂率100%）、死亡螺旋（保费×3.2、池中高风险占比2.4倍于人群） | 既往症折算 κ=100% vs 50% 的存续临界线 |
| `projects/p03_dip_treadmill` DIP 点数法公地博弈 | 设备军备竞赛囚徒困境（100%收敛）、踏车效应（总点数×2.3、前三年点值贬16%）、申康信息公开均值收敛（Q4 −23.4% / Q1 +2.8%） | 四种机制补丁排序（C机构硬总额 > D按人头 > B稽核 > A边际点值） |
| `projects/p04_hierarchy_pay` 分级诊疗与薪酬反腐 | Acton 时间价格模型、Becker 威慑 + Nagin 确定性>严厉性、多任务挤出（2.4 vs 6.2） | 固定薪酬占比 ω 倒U扫描 |
| `projects/p05_drug_market` 药品市场（课程论文主稿核心） | 纳什议价单调性 5 项检验过 4 项（d_F↑→P↑、d_P↑→P↓、FC 无关、SMA 双药排序）、仿制药悖论（原研 123 vs 100）+ FDA 降幅阶梯（ρ=0.80） | 原研涨价 × 参考支付标准 + HTE |

各场景的白话解读见 [结果解读.md](结果解读.md)（模拟了什么 / 验证了什么 / What-if 推演出了什么）。智能体主体设计详见 [AGENTS.md](AGENTS.md)（主体 × 画像维度 × 决策 × 对应实验总表）。

## 快速开始

```bash
# 需要 Python 3.10+，依赖：requests numpy pandas matplotlib
export KIMI_BASE_URL=...   # 任意 OpenAI 兼容端点（不含 /v1）
export KIMI_API_KEY=...

# 运行单个项目（全部实验）
python -m projects.p01_moral_hazard.run

# 只运行某个实验（断点续跑，LLM 结果磁盘缓存于 runs/.llm_cache）
python -m projects.p02_adverse_selection.run exp22
```

输出写入 `runs/<项目>-<时间戳>/`：原始 CSV、图（PNG）、`report.md`（含校验结论 ✅/❌）。

## 架构

- `simcore/llm.py` — OpenAI 兼容客户端：磁盘缓存（断点续跑）、并发、JSON 结构化决策、完全相同提示自动去重。
- `simcore/plotting.py` / `report.py` / `utils.py` — CJK 绘图、Markdown 报告、运行目录。
- `projects/*/run.py` — 各项目自包含实验脚本，模式统一：**LLM 智能体只做行为决策；费用/预算/赔付由确定性规则引擎记账**（避免让模型"算钱"）。

## 设计原则与已知局限

1. **校准优先**：每个项目先通过经典理论/历史实证校验，再开放 What-if；校验结论直接印在报告里（含未通过项，如 P05 的『买方集中→P↓』在 n=3 快速档下未过）。
2. **快速验证档**：每情景 20–60 个智能体、2–3 次重复；重复完全相同的提示会被去重为一次抽样（方差被低估，均值不受影响）。
3. **硅基偏差**：LLM 存在道德美化（需用真实财务压力画像校正）与风险厌恶偏弱（死亡螺旋或早于现实）；实验 4.2 用第三人称利益计算框架部分绕开伦理护栏。
4. **方法边界**：所有仿真结论仅用于机制复现、政策假说生成与排序预筛，不能替代真实数据的因果评估（Bunching / DID / 面板）。
