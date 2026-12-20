"""Read the small, flat front-matter dialect used by AOX primitive cards."""
import json
import re
from pathlib import Path

from . import ROOT
from .state import state_dir


def load_modes(registry=None, root=ROOT, overrides=True):
    folders = [Path(root) / "modes"]
    if overrides:
        folders.append(state_dir() / "modes")
    cards = {}
    for folder in folders:
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.md")):
            raw = path.read_text(encoding="utf-8-sig")
            match = re.fullmatch(r"---\r?\n(.*?)\r?\n---\r?\n(.*)", raw, re.S)
            if not match:
                raise ValueError(f"Invalid front matter in {path}")
            card = {}
            for line in match[1].splitlines():
                key, sep, val = line.partition(":")
                if not sep or not val.strip() or not key.isidentifier() or key in card:
                    raise ValueError(f"Invalid or duplicate field in {path}: {line}")
                card[key] = val.strip()
            if (
                card.get("id") != path.stem
                or card.get("access") not in {"read", "write"}
                or not card.get("output")
                or not card.get("name")
                or not card.get("max_rounds", "").isdigit()
                or int(card["max_rounds"]) < 1
            ):
                raise ValueError(f"Invalid mode metadata: {path}")
            for key in ("exec", "diff"):
                if card.get(key) not in ("true", "false"):
                    raise ValueError(f"Expected boolean {key} in {path}")
                card[key] = card[key] == "true"
            card["max_rounds"] = int(card["max_rounds"])
            sections = re.split(r"\r?\n=== 再来一轮 ===\r?\n", match[2], maxsplit=1)
            body, follow = sections[0], sections[1] if len(sections) > 1 else ""
            if not body.strip():
                raise ValueError(f"Empty mode body: {path}")
            card.update(body=body.strip(), followup=follow.strip())
            cards[path.stem] = card
    return cards


def compose_prompt(card, task, profile=None, diff=None, round_number=1, write_paths=()):
    if not 1 <= round_number <= card["max_rounds"]:
        raise ValueError("Round outside mode limit")
    blocks = [card["body"]]
    if round_number > 1 and card["followup"]:
        blocks.append(card["followup"])
    blocks.extend([task, "[运行约束]", "禁止再派子代理。"])
    blocks.append(
        "工作区严格只读。"
        if card["access"] == "read"
        else "仅可写入独占路径：" + json.dumps(write_paths, ensure_ascii=False)
    )
    if not card["exec"]:
        blocks.append("禁止执行项目命令。")
    if profile:
        blocks.append(json.dumps(profile, ensure_ascii=False))
    if getattr(profile, "rules", ""):
        blocks.append(profile.rules)
    if diff is not None:
        blocks.extend(["[diff 附件]", diff.get("path") or diff["diff"]])
    return "\n\n".join(blocks)
