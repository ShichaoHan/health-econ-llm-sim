"""冒烟测试：验证 LLM 客户端与结构化决策。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from simcore.llm import LLMClient

client = LLMClient(cache_dir=Path(__file__).parent / "runs" / ".llm_cache")

# 1) 普通对话
out = client.chat("你是一个助手。", "用一句话回答：1+1等于几？", max_tokens=300)
print("[chat]", out[:100])

# 2) 结构化决策：模拟一个患者在不同共付率下选择医疗消费
sys_p = "你扮演一位中国城镇居民患者，根据给定的经济状况和病情做出符合自身利益的理性决策。"
user_p = (
    "你今年45岁，月收入6000元，患有高血压需要长期服药。"
    "本月药费全额价格为300元，医保共付率为30%（即你自付30%）。"
    "请决定本月是否按医嘱足量购药。"
)
d = client.decide(sys_p, user_p, '{"choice": "足量购药/减量/停药", "reason": "<=20字"}', max_tokens=400)
print("[decide]", d)

# 3) 并发
prompts = [(sys_p, user_p.replace("30%", f"{c}%")) for c in (10, 50, 90)]
ds = client.decide_many(prompts, '{"choice": "足量购药/减量/停药", "reason": "<=20字"}', max_tokens=400)
for c, x in zip((10, 50, 90), ds):
    print(f"[copay {c}%]", x)

print("[stats]", client.stats)
