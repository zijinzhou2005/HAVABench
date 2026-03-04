#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
from pathlib import Path

# =========================
# 全局配置（你可直接改这里）
# =========================
OUT_PATH = Path("/inspire/hdd/project/qproject-fundationmodel/sujiadi-p-sujiadi/zhouzijin/Benchmark/prompts_draft/prompt_speech_draft.json")

SCENARIOS = ["monologue", "dialogue"]          # 2
TEXTS = ["with_text", "no_text"]               # 2
LANGUAGES = ["zh", "en"]                       # 2
STYLES = ["news_anchor", "vlog", "lecture", "storytelling", "customer_service", "interview_answer"]  # 6

TASK = "speech"
ID_PREFIX = "speech_"
ID_WIDTH = 4  # speech_0001 ... speech_0048

# =========================
# 生成 48 条草稿
# =========================
items = []
idx = 1
for scenario in SCENARIOS:
    for text in TEXTS:
        for language in LANGUAGES:
            for style in STYLES:
                item = {
                    "id": f"{ID_PREFIX}{idx:0{ID_WIDTH}d}",
                    "task": TASK,
                    "scenario": scenario,
                    "text": text,
                    "language": language,
                    "style": style,
                    "prompt": ""  # 草稿：先留空，后续你再填
                }
                items.append(item)
                idx += 1

assert len(items) == 48, f"Expected 48 items, got {len(items)}"

# =========================
# 写出 JSON 文件（格式化便于检查）
# =========================
OUT_PATH.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"[OK] Wrote {len(items)} items -> {OUT_PATH.resolve()}")
