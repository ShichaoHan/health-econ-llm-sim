"""OpenAI 兼容 LLM 客户端：磁盘缓存 + 并发 + 结构化 JSON 决策。

默认读取环境变量 KIMI_BASE_URL / KIMI_API_KEY（本机 Kimi 网关），
也可显式传入任意 OpenAI 兼容端点。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests

DEFAULT_MODEL = "kimi-k2.5"


class LLMClient:
    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        cache_dir: str | Path = "runs/.llm_cache",
        max_workers: int = 12,
        temperature: float = 1.0,
        max_tokens: int = 900,
        timeout: int = 120,
        use_cache: bool = True,
    ):
        base_url = base_url or os.environ.get("KIMI_BASE_URL", "")
        self.base_url = base_url.rstrip("/") + "/v1/chat/completions"
        self.api_key = api_key or os.environ.get("KIMI_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("未找到 API key：请设置 KIMI_API_KEY 或显式传入 api_key")
        self.model = model
        self.max_workers = max_workers
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.use_cache = use_cache
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.stats = {"calls": 0, "cache_hits": 0, "errors": 0}

    # ---------- 底层调用 ----------
    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def _make_key(self, payload: dict) -> str:
        blob = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def chat(
        self,
        system: str,
        user: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
        retries: int = 4,
    ) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
        }
        key = self._make_key(payload)
        if self.use_cache:
            p = self._cache_path(key)
            if p.exists():
                with self._lock:
                    self.stats["cache_hits"] += 1
                return json.loads(p.read_text(encoding="utf-8"))["content"]

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        last_err: Exception | None = None
        for attempt in range(retries):
            try:
                r = requests.post(
                    self.base_url, headers=headers, json=payload, timeout=self.timeout
                )
                if r.status_code != 200:
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
                data = r.json()
                content = data["choices"][0]["message"].get("content") or ""
                if not content.strip():
                    # 推理模型可能把 token 用在 reasoning 上导致 content 为空，重试并放大 max_tokens
                    payload["max_tokens"] = int(payload["max_tokens"] * 1.5)
                    raise RuntimeError("empty content (reasoning overflow)")
                if self.use_cache:
                    self._cache_path(key).write_text(
                        json.dumps({"content": content}, ensure_ascii=False),
                        encoding="utf-8",
                    )
                with self._lock:
                    self.stats["calls"] += 1
                return content
            except Exception as e:  # noqa: BLE001
                last_err = e
                with self._lock:
                    self.stats["errors"] += 1
                time.sleep(min(2 ** attempt, 20))
        raise RuntimeError(f"LLM 调用失败（重试 {retries} 次）: {last_err}")

    def chat_many(
        self,
        prompts: list[tuple[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        desc: str = "",
    ) -> list[str]:
        """并发执行一组 (system, user) 提示，按输入顺序返回。自动去重完全相同（含温度/token）的提示。"""
        uniq: dict[tuple, list[int]] = {}
        for i, pair in enumerate(prompts):
            uniq.setdefault((pair[0], pair[1], temperature, max_tokens), []).append(i)
        results: list[str | None] = [None] * len(prompts)
        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            fut2key = {
                ex.submit(self.chat, k[0], k[1], k[2], k[3]): k for k in uniq
            }
            done = 0
            for fut in as_completed(fut2key):
                k = fut2key[fut]
                res = fut.result()
                for i in uniq[k]:
                    results[i] = res
                done += 1
                if desc and done % 50 == 0:
                    print(f"    [{desc}] {done}/{len(uniq)} (去重后)", flush=True)
        return results  # type: ignore[return-value]

    # ---------- 结构化决策 ----------
    @staticmethod
    def parse_json(text: str) -> dict[str, Any]:
        """从模型输出中提取第一个 JSON 对象。"""
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not m:
            raise ValueError(f"no JSON in output: {text[:200]}")
        return json.loads(m.group(0))

    def decide(
        self,
        system: str,
        user: str,
        schema_hint: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """要求模型只输出 JSON。schema_hint 示例：'{"choice": "A或B", "reason": "<=20字"}'"""
        prompt = (
            user
            + "\n\n【输出要求】只输出一个 JSON 对象，不要输出任何其他文字。格式：\n"
            + schema_hint
        )
        last: Exception | None = None
        for _ in range(3):
            try:
                return self.parse_json(self.chat(system, prompt, temperature, max_tokens))
            except Exception as e:  # noqa: BLE001
                last = e
                prompt += "\n（上次输出无法解析，请严格只输出 JSON）"
        raise RuntimeError(f"决策解析失败: {last}")

    def decide_many(
        self,
        prompts: list[tuple[str, str]],
        schema_hint: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
        desc: str = "",
    ) -> list[dict[str, Any]]:
        """并发结构化决策。每个元素为 (system, user)；自动追加 JSON 输出要求。"""
        full = [
            (
                s,
                u
                + "\n\n【输出要求】只输出一个 JSON 对象，不要输出任何其他文字。格式：\n"
                + schema_hint,
            )
            for s, u in prompts
        ]
        raw = self.chat_many(full, temperature, max_tokens, desc=desc)
        out: list[dict[str, Any]] = []
        n_bad = 0
        for text in raw:
            try:
                out.append(self.parse_json(text))
            except Exception:  # noqa: BLE001
                n_bad += 1
                out.append({"_parse_error": True, "_raw": text[:300]})
        if n_bad:
            print(f"    [warn] {n_bad}/{len(raw)} 条输出解析失败", flush=True)
        return out
