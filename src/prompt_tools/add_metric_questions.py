from __future__ import annotations

import argparse
import json
from pathlib import Path


QUESTION_BANK = {
    "A1_Speech_Naturalness": [
        "Please ignore whether the spoken content is correct and judge only from the audio itself. Determine whether the human voice is overall natural, coherent, and close to real human speech, without obvious unnaturalness or artifacts that affect listening quality.\n\nChoose only one option:\nA. Fully meets the criterion\nB. Mostly meets the criterion\nC. Does not meet the criterion\n\nYou must first output the option, then give a brief reason.",
        "Please ignore whether the spoken content is correct and judge only from the audio itself. Determine whether the human voice is free from obvious stitching, abrupt breaks, jumps, stuttering, or local dropouts between phrases or sentences.\n\nChoose only one option:\nA. Fully meets the criterion\nB. Mostly meets the criterion\nC. Does not meet the criterion\n\nYou must first output the option, then give a brief reason.",
        "Please ignore whether the spoken content is correct and judge only from the audio itself. Determine whether the human voice is free from obvious abnormal noise or distortion, such as popping, electrical noise, buzzing, compression distortion, metallic quality, or hollow resonance.\n\nChoose only one option:\nA. Fully meets the criterion\nB. Mostly meets the criterion\nC. Does not meet the criterion\n\nYou must first output the option, then give a brief reason.",
        "Please ignore whether the spoken content is correct and judge only from the audio itself. Determine whether the voice quality and speaking manner sound close to a real person speaking, rather than clearly mechanical, rigid, over-smoothed, or strongly synthetic.\n\nChoose only one option:\nA. Fully meets the criterion\nB. Mostly meets the criterion\nC. Does not meet the criterion\n\nYou must first output the option, then give a brief reason.",
        "Please ignore whether the spoken content is correct and judge only from the audio itself. Determine whether the human voice remains stable throughout the whole utterance, without becoming worse later, drifting in voice quality, degrading in clarity, or showing stronger artifacts over time.\n\nChoose only one option:\nA. Fully meets the criterion\nB. Mostly meets the criterion\nC. Does not meet the criterion\n\nYou must first output the option, then give a brief reason.",
    ],
    "A_Speech_Naturalness": [
        "You will evaluate only the audio. Focus only on the human voice. Ignore the meaning or correctness of the spoken content. Determine whether the speech sounds natural and human-like overall, rather than synthetic, mechanical, overly smoothed, or artificially generated.\n\nChoose only one option:\nA. Fully meets the criterion: the speech sounds clearly natural and human-like\nB. Mostly meets the criterion: the speech is mostly natural, but some mild unnaturalness is noticeable\nC. Does not meet the criterion: the speech sounds clearly unnatural, synthetic, or mechanical\n\nOutput format:\nOption: <A/B/C>\nReason: <one short sentence>",
        "You will evaluate only the audio. Focus only on the continuity and fluency of the speech. Ignore the meaning or correctness of the spoken content. Determine whether the speech flows smoothly from phrase to phrase and sentence to sentence, without obvious breaks, jumps, fragmentation, or stitched-sounding transitions.\n\nChoose only one option:\nA. Fully meets the criterion: the speech is clearly smooth and continuous\nB. Mostly meets the criterion: the speech is generally smooth, but a few minor discontinuities are noticeable\nC. Does not meet the criterion: the speech has obvious breaks, jumps, or fragmented transitions\n\nOutput format:\nOption: <A/B/C>\nReason: <one short sentence>",
        "You will evaluate only the audio. Focus only on the voice quality and speaking style. Ignore the meaning or correctness of the spoken content. Determine whether the voice sounds like a real person speaking naturally, rather than having obvious robotic tone, rigid delivery, over-smoothed pronunciation, or unnatural articulation.\n\nChoose only one option:\nA. Fully meets the criterion: the voice sounds clearly human-like and natural\nB. Mostly meets the criterion: the voice is partly human-like, but some synthetic characteristics are noticeable\nC. Does not meet the criterion: the voice sounds clearly robotic, synthetic, or unnatural\n\nOutput format:\nOption: <A/B/C>\nReason: <one short sentence>",
        "You will evaluate only the audio. Focus only on prosody, including rhythm, pauses, stress, and intonation. Ignore the meaning or correctness of the spoken content. Determine whether the speech has natural human-like prosody, rather than sounding flat, rigid, randomly paused, or unnaturally segmented.\n\nChoose only one option:\nA. Fully meets the criterion: the prosody, rhythm, and pauses sound natural\nB. Mostly meets the criterion: the prosody is generally natural, but some mild unnatural pausing or intonation is noticeable\nC. Does not meet the criterion: the speech has clearly unnatural prosody, rhythm, or pausing\n\nOutput format:\nOption: <A/B/C>\nReason: <one short sentence>",
        "You will evaluate only the audio. Focus on whether the speech remains natural and stable throughout the utterance. Ignore the meaning or correctness of the spoken content. Determine whether the voice stays consistent and human-like over time, without noticeable drift, instability, or increasing synthetic artifacts.\n\nChoose only one option:\nA. Fully meets the criterion: the speech stays natural and stable throughout\nB. Mostly meets the criterion: the speech is mostly stable, but some minor instability appears\nC. Does not meet the criterion: the speech becomes noticeably unstable or unnatural over time\n\nOutput format:\nOption: <A/B/C>\nReason: <one short sentence>",
    ],
    "A_Speech_Naturalness_Artifact": [
        "Please ignore whether the spoken content is correct and judge only from the audio itself. Determine whether the human voice is overall natural, coherent, and close to real human speech, without obvious unnaturalness or artifacts that affect listening quality.\n\nChoose only one option:\nA. Fully meets the criterion\nB. Mostly meets the criterion\nC. Does not meet the criterion\n\nYou must first output the option, then give a brief reason.",
        "Please ignore whether the spoken content is correct and judge only from the audio itself. Determine whether the human voice is free from obvious stitching, abrupt breaks, jumps, stuttering, or local dropouts between phrases or sentences.\n\nChoose only one option:\nA. Fully meets the criterion\nB. Mostly meets the criterion\nC. Does not meet the criterion\n\nYou must first output the option, then give a brief reason.",
        "Please ignore whether the spoken content is correct and judge only from the audio itself. Determine whether the human voice is free from obvious abnormal noise or distortion, such as popping, electrical noise, buzzing, compression distortion, metallic quality, or hollow resonance.\n\nChoose only one option:\nA. Fully meets the criterion\nB. Mostly meets the criterion\nC. Does not meet the criterion\n\nYou must first output the option, then give a brief reason.",
        "Please ignore whether the spoken content is correct and judge only from the audio itself. Determine whether the voice quality and speaking manner sound close to a real person speaking, rather than clearly mechanical, rigid, over-smoothed, or strongly synthetic.\n\nChoose only one option:\nA. Fully meets the criterion\nB. Mostly meets the criterion\nC. Does not meet the criterion\n\nYou must first output the option, then give a brief reason.",
        "Please ignore whether the spoken content is correct and judge only from the audio itself. Determine whether the human voice remains stable throughout the whole utterance, without becoming worse later, drifting in voice quality, degrading in clarity, or showing stronger artifacts over time.\n\nChoose only one option:\nA. Fully meets the criterion\nB. Mostly meets the criterion\nC. Does not meet the criterion\n\nYou must first output the option, then give a brief reason.",
    ],
}


def infer_metric(target: Path) -> str:
    return target.stem


def load_prompt_list(target: Path) -> list[dict]:
    data = json.loads(target.read_text(encoding="utf-8"))
    if isinstance(data, list):
        items = data
    elif isinstance(data, dict):
        items = data.get("samples")
        if not isinstance(items, list):
            raise ValueError(f"{target} must contain a JSON list or an object with a `samples` list.")
    else:
        raise ValueError(f"{target} must contain a JSON list or an object root.")

    normalized: list[dict] = []
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Item {index} in {target} must be a JSON object.")
        normalized.append(item)
    return normalized


def attach_questions(prompt_items: list[dict], questions: list[str]) -> list[dict]:
    updated_items: list[dict] = []
    for item in prompt_items:
        updated = dict(item)
        for key in list(updated):
            if key.startswith("Q") and key[1:].isdigit():
                updated.pop(key, None)
        updated["mllm_questions"] = []
        for index, question in enumerate(questions, start=1):
            updated[f"Q{index}"] = question
            updated["mllm_questions"].append(
                {
                    "id": f"Q{index}",
                    "focus": "general",
                    "text": question,
                }
            )
        updated_items.append(updated)
    return updated_items


def update_file(target: Path, metric: str) -> None:
    if metric not in QUESTION_BANK:
        supported = ", ".join(sorted(QUESTION_BANK))
        raise ValueError(f"Unsupported metric '{metric}'. Supported metrics: {supported}")

    raw_data = json.loads(target.read_text(encoding="utf-8"))
    prompt_items = load_prompt_list(target)
    updated_items = attach_questions(prompt_items, QUESTION_BANK[metric])
    if isinstance(raw_data, dict):
        raw_data = dict(raw_data)
        raw_data["samples"] = updated_items
        output_data = raw_data
    else:
        output_data = updated_items
    target.write_text(json.dumps(output_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Updated {target} with {len(QUESTION_BANK[metric])} questions for {metric}.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Attach evaluation questions (Q1, Q2, ...) to each prompt item in a prompt JSON file.",
    )
    parser.add_argument(
        "targets",
        nargs="+",
        type=Path,
        help="One or more prompt JSON files to update in place.",
    )
    parser.add_argument(
        "--metric",
        help="Metric key to use. Defaults to inferring from each target filename.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for target in args.targets:
        metric = args.metric or infer_metric(target)
        update_file(target, metric)


if __name__ == "__main__":
    main()
