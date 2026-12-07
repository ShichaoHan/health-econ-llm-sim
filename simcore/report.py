"""Markdown 实验报告生成器。"""
from __future__ import annotations

from pathlib import Path


class Report:
    def __init__(self, title: str):
        self.parts: list[str] = [f"# {title}\n"]

    def h2(self, text: str) -> "Report":
        self.parts.append(f"\n## {text}\n")
        return self

    def h3(self, text: str) -> "Report":
        self.parts.append(f"\n### {text}\n")
        return self

    def p(self, text: str) -> "Report":
        self.parts.append(text + "\n")
        return self

    def bullet(self, items: list[str]) -> "Report":
        self.parts.extend(f"- {it}\n" for it in items)
        return self

    def table(self, headers: list[str], rows: list[list]) -> "Report":
        self.parts.append("| " + " | ".join(headers) + " |\n")
        self.parts.append("|" + "---|" * len(headers) + "\n")
        for r in rows:
            self.parts.append("| " + " | ".join(str(x) for x in r) + " |\n")
        return self

    def fig(self, path: Path, caption: str = "") -> "Report":
        self.parts.append(f"\n![{caption}]({path.name})\n")
        if caption:
            self.parts.append(f"*{caption}*\n")
        return self

    def verdict(self, passed: bool, text: str) -> "Report":
        mark = "✅ 通过" if passed else "❌ 未通过"
        self.parts.append(f"\n> **校验结论：{mark}** — {text}\n")
        return self

    def write(self, path: Path) -> Path:
        path.write_text("".join(self.parts), encoding="utf-8")
        return path
