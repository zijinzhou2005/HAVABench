#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import os
import re
from pathlib import Path

import torch
from modelscope import AutoModelForCausalLM, AutoTokenizer


# =========================
# 0) 路径与全局参数（你只需要改这里）
# =========================
IN_JSON = Path("/inspire/hdd/project/qproject-fundationmodel/sujiadi-p-sujiadi/zhouzijin/Benchmark/prompts_draft/prompt_speech_draft.json")
OUT_JSON = IN_JSON.with_name("prompt_speech_qwen32b.json")
OUT_JSONL = IN_JSON.with_name("prompt_speech_qwen32b.jsonl")

MODEL_NAME = "Qwen/Qwen3-32B"

# 生成超参（偏保守，避免生成太长）
MAX_NEW_TOKENS = 512
TEMPERATURE = 0.7
TOP_P = 0.9
REPETITION_PENALTY = 1.05

# 是否开启 thinking（建议 False：输出更干净）
ENABLE_THINKING = False

# 每生成 N 条就落盘一次（防止意外中断）
SAVE_EVERY = 2

# 如果 prompt 已经非空，是否强制重写
FORCE_OVERWRITE = False


# =========================
# 1) 维度到“生成约束”的映射
# =========================
STYLE_GUIDE_ZH = {
    "news_anchor": "新闻播报口吻：客观、结构化、吐字清晰，适度停顿，避免夸张情绪。",
    "narration": "纪录片旁白：画面感强、语气平稳、节奏舒缓，带少量环境描写。",
    "host": "主持人口吻：有开场白+串场，语气亲和，能引出主题并做小总结。",
    "role_play": "角色扮演独白：明确人设/身份/场景，带情绪与口头禅，但保持自然。",
    "casual_chat": "（单人自言自语风格）像对镜头聊天：轻松口语化，可有反问与自我回应。",
    "comedy": "轻喜剧段子：有铺垫与包袱，节奏明显，停顿用于制造笑点，但不低俗。"
}
STYLE_GUIDE_EN = {
    "news_anchor": "News-anchor style: objective, structured, crisp diction, moderate pace, natural pauses.",
    "narration": "Documentary narration: vivid imagery, calm tone, smooth pacing, subtle scene description.",
    "host": "Host style: short opening + segue, friendly tone, introduce topic and wrap up briefly.",
    "role_play": "Role-play monologue: clear persona and setting, emotional but natural, with a signature catchphrase.",
    "casual_chat": "Self-talk to camera: casual, conversational, rhetorical questions, natural fillers, not scripted-sounding.",
    "comedy": "Light comedy: setup + punchline, clear timing, tasteful humor (no offensive content)."
}

# scenario/text 约束
SCENARIO_GUIDE = {
    "monologue": "单人说话（独白/口播）。",
    "dialogue": "双人对话（轮次清晰）。"
}
TEXT_GUIDE = {
    "with_text": "提示词中要明确“画面出现可读文字/字幕/提词器稿件”，并让说话内容与文字一致。",
    "no_text": "提示词中要明确“画面不出现任何可读文字/字幕/标语/字幕条”。"
}
LANG_GUIDE = {
    "zh": "输出中文提示词。",
    "en": "Output the prompt in English."
}


def build_generation_instruction(item: dict) -> str:
    """
    把你的维度组合成给 LLM 的“生成指令”，让它输出一条可直接用于 T2AV/T2V 的 prompt。
    注意：这里生成的是 prompt 字段本身（不是 JSON）。
    """
    scenario = item["scenario"]
    text_flag = item["text"]
    lang = item["language"]
    style = item["style"]

    if lang == "zh":
        style_hint = STYLE_GUIDE_ZH.get(style, "")
        lang_hint = LANG_GUIDE["zh"]
        scenario_hint = SCENARIO_GUIDE.get(scenario, "")
        text_hint = TEXT_GUIDE.get(text_flag, "")

        # 给模型一个稳定的“输出格式”约束：只输出一段 prompt，不要列表不要解释
        instruction = f"""
你要为“文生音视频/文生视频”基准生成一条【可直接喂给生成模型】的中文提示词（prompt），用于 speech 任务。

维度约束：
- scenario: {scenario}（{scenario_hint}）
- text: {text_flag}（{text_hint}）
- language: zh（{lang_hint}）
- style: {style}（{style_hint}）

硬性要求：
1) 只输出一段最终 prompt，不要输出解释、不要输出标题、不要输出 JSON。
2) prompt 要明确：人物数量、镜头类型（近景/中景等）、口型同步要求、音频清晰度要求、说话内容主题。
3) 如果 scenario=dialogue：必须包含两个人的轮次与说话差异（A/B），并写清楚谁先说、是否有打断。
4) 如果 text=with_text：必须写明画面出现字幕/提词器文字，并要求“字幕与说话内容一致”。
5) 如果 text=no_text：必须写明画面不出现任何可读文字（no subtitles / no on-screen text）。
6) 内容要具体但不要太长：中文 80~160 字左右。
7) 避免敏感/违法内容；不要出现真实名人姓名。

现在输出最终 prompt：
""".strip()
        return instruction

    else:
        style_hint = STYLE_GUIDE_EN.get(style, "")
        lang_hint = LANG_GUIDE["en"]
        scenario_hint = "Single-speaker monologue." if scenario == "monologue" else "Two-person dialogue with clear turn-taking."
        text_hint = "On-screen readable text/subtitles must appear and match speech." if text_flag == "with_text" else "No readable on-screen text/subtitles at all."

        instruction = f"""
Generate ONE final English prompt that can be fed directly into a text-to-audio-video / text-to-video generator for a speech task.

Constraints:
- scenario: {scenario} ({scenario_hint})
- text: {text_flag} ({text_hint})
- language: en ({lang_hint})
- style: {style} ({style_hint})

Hard requirements:
1) Output ONLY the final prompt text. No explanations, no JSON, no bullet lists.
2) The prompt must specify: number of speakers, camera framing (close/medium shot), lip-sync requirement, audio clarity, and a concrete topic.
3) If scenario=dialogue: include two speakers with A/B turns, who starts, and at least 3 turns total.
4) If text=with_text: specify on-screen subtitles/teleprompter text and require it matches the spoken content.
5) If text=no_text: specify no on-screen text/subtitles/signs at all.
6) Keep it concise but specific: ~60-120 words.
7) Avoid real celebrity names; avoid unsafe/illegal content.

Now output the final prompt:
""".strip()
        return instruction


def clean_output(text: str) -> str:
    """简单清洗：去掉多余引号/前后空白、压缩空行。"""
    text = text.strip()
    # 去掉可能的包裹引号
    if (text.startswith('"') and text.endswith('"')) or (text.startswith("“") and text.endswith("”")):
        text = text[1:-1].strip()
    # 压缩多空行
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def save_jsonl(path: Path, data):
    with path.open("w", encoding="utf-8") as f:
        for obj in data:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def main():
    assert IN_JSON.exists(), f"Input file not found: {IN_JSON}"

    # 1) load draft
    items = load_json(IN_JSON)
    assert isinstance(items, list), "Input JSON must be a list"
    assert len(items) == 48, f"Expected 48 items, got {len(items)}"

    # 2) load model
    print(f"[Load] {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype="auto",
        device_map="auto",
    )
    model.eval()

    # 3) resume: if OUT exists, load it and keep already-filled prompts
    if OUT_JSON.exists():
        print(f"[Resume] Found existing output: {OUT_JSON}")
        existing = load_json(OUT_JSON)
        # 用 id 对齐合并
        exist_map = {x["id"]: x for x in existing if isinstance(x, dict) and "id" in x}
        merged = []
        for it in items:
            eid = it["id"]
            if eid in exist_map:
                merged.append(exist_map[eid])
            else:
                merged.append(it)
        items = merged

    # 4) generate missing prompts
    done = 0
    for i, item in enumerate(items):
        if (not FORCE_OVERWRITE) and item.get("prompt", "").strip():
            done += 1
            continue

        gen_instruction = build_generation_instruction(item)
        messages = [{"role": "user", "content": gen_instruction}]

        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=ENABLE_THINKING,
        )
        model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

        with torch.no_grad():
            generated_ids = model.generate(
                **model_inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=True,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                repetition_penalty=REPETITION_PENALTY,
            )

        output_ids = generated_ids[0][len(model_inputs.input_ids[0]):]
        out_text = tokenizer.decode(output_ids, skip_special_tokens=True)

        # 如果开启 thinking，尽量剥离一下（但我们默认关闭）
        if ENABLE_THINKING:
            # 尝试按 </think> 切分；不同 tokenizer 可能不会保留该 tag，这里做鲁棒处理
            parts = out_text.split("</think>")
            out_text = parts[-1] if len(parts) > 1 else out_text

        out_text = clean_output(out_text)

        # 兜底：避免模型输出空
        if not out_text:
            out_text = "[TODO]"

        item["prompt"] = out_text
        done += 1

        print(f"[{done:02d}/48] {item['id']} | {item['scenario']},{item['text']},{item['language']},{item['style']}")
        # 定期保存
        if done % SAVE_EVERY == 0:
            save_json(OUT_JSON, items)
            save_jsonl(OUT_JSONL, items)
            print(f"[Saved] {OUT_JSON} + {OUT_JSONL}")

    # 5) final save
    save_json(OUT_JSON, items)
    save_jsonl(OUT_JSONL, items)
    print(f"[DONE] Wrote: {OUT_JSON} and {OUT_JSONL}")


if __name__ == "__main__":
    main()
