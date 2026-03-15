import os
import json
import subprocess
from pathlib import Path

import torch
import torchaudio
from torchmetrics.audio.dnsmos import DeepNoiseSuppressionMeanOpinionScore


# =========================
# Config
# =========================
PROMPT_JSON = "data/prompts/prompt_all.json"
VIDEO_DIR = "videos/LTX2/LTX2_prompt_all"

# 结果文件夹：放到 outputs 下，并保持和输入视频目录同名
VIDEO_DIR_PATH = Path(VIDEO_DIR)
RESULT_DIR = str(Path("outputs") / VIDEO_DIR_PATH.parent.name / VIDEO_DIR_PATH.name)

MODEL_NAME = "LTX2"
SAVE_PER_SAMPLE = True

RUN_EXPERT = True
RUN_MLLM = False   # 先关掉，当前只做 DNSMOS

# expert dimensions
EXPERT_DIMENSIONS = ["A", "V", "AV", "AT", "VT"]

# 临时音频目录
TMP_AUDIO_DIR = os.path.join(RESULT_DIR, "_tmp_audio")

# DNSMOS
DNSMOS_SR = 16000
DNSMOS_PERSONALIZED = False


# =========================
# Helper
# =========================
def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def get_video_path(video_dir, sample_id):
    return os.path.join(video_dir, f"{sample_id}.mp4")

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def extract_audio(video_path, wav_path, sr=16000):
    """
    用 ffmpeg 从 mp4 抽取单声道 wav
    """
    ensure_dir(os.path.dirname(wav_path))

    cmd = [
        "ffmpeg",
        "-y",
        "-i", video_path,
        "-ac", "1",
        "-ar", str(sr),
        wav_path
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return wav_path


# =========================
# DNSMOS
# =========================
dnsmos_metric = DeepNoiseSuppressionMeanOpinionScore(
    fs=DNSMOS_SR,
    personalized=DNSMOS_PERSONALIZED
)

def run_dnsmos(wav_path):
    wav, sr = torchaudio.load(wav_path)

    # 转单声道
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)

    # 重采样
    if sr != DNSMOS_SR:
        wav = torchaudio.functional.resample(wav, sr, DNSMOS_SR)

    wav = wav.squeeze(0)

    with torch.no_grad():
        score = dnsmos_metric(wav)

    # torchmetrics 的 DNSMOS 一般输出:
    # [p808_mos, mos_sig, mos_bak, mos_ovr]
    return {
        "p808_mos": float(score[0]),
        "mos_sig": float(score[1]),
        "mos_bak": float(score[2]),
        "mos_ovr": float(score[3])
    }


# =========================
# Expert pipeline
# =========================
def run_expert_pipeline(sample, video_path):
    result = {}
    dims = sample.get("dimension", [])

    if "A" in dims:
        result["A"] = run_audio_experts(sample, video_path)

    if "V" in dims:
        result["V"] = run_video_experts(sample, video_path)

    if "AV" in dims:
        result["AV"] = run_av_experts(sample, video_path)

    if "AT" in dims:
        result["AT"] = run_at_experts(sample, video_path)

    if "VT" in dims:
        result["VT"] = run_vt_experts(sample, video_path)

    return result

def run_audio_experts(sample, video_path):
    scores = {}

    sample_id = sample["id"]
    wav_path = os.path.join(TMP_AUDIO_DIR, f"{sample_id}.wav")
    extract_audio(video_path, wav_path, sr=DNSMOS_SR)

    scores["dnsmos"] = run_dnsmos(wav_path)
    return scores

def run_video_experts(sample, video_path):
    return {}

def run_av_experts(sample, video_path):
    return {}

def run_at_experts(sample, video_path):
    return {}

def run_vt_experts(sample, video_path):
    return {}


# =========================
# MLLM pipeline
# =========================
def run_mllm_pipeline(sample, video_path):
    # 先留空，后面再接
    return {}


# =========================
# Summary
# =========================
def summarize_results(all_results):
    """
    这里只先汇总 DNSMOS
    """
    summary = {
        "num_samples": len(all_results),
        "A": {
            "dnsmos": {
                "p808_mos": [],
                "mos_sig": [],
                "mos_bak": [],
                "mos_ovr": []
            }
        }
    }

    for item in all_results:
        expert = item.get("expert", {})
        audio_scores = expert.get("A", {})
        dnsmos = audio_scores.get("dnsmos", None)
        if dnsmos is None:
            continue

        for k in ["p808_mos", "mos_sig", "mos_bak", "mos_ovr"]:
            if k in dnsmos:
                summary["A"]["dnsmos"][k].append(dnsmos[k])

    mean_summary = {"num_samples": len(all_results), "A": {"dnsmos_mean": {}}}
    for k, vals in summary["A"]["dnsmos"].items():
        if len(vals) > 0:
            mean_summary["A"]["dnsmos_mean"][k] = sum(vals) / len(vals)
        else:
            mean_summary["A"]["dnsmos_mean"][k] = None

    return mean_summary


# =========================
# Main
# =========================
def main():
    ensure_dir(RESULT_DIR)
    ensure_dir(TMP_AUDIO_DIR)

    samples = load_json(PROMPT_JSON)
    all_results = []

    for sample in samples:
        sample_id = sample["id"]
        video_path = get_video_path(VIDEO_DIR, sample_id)

        if not os.path.exists(video_path):
            print(f"[Skip] video not found: {video_path}")
            continue

        one_result = {
            "id": sample_id,
            "prompt": sample["prompt"],
            "video_path": video_path,
            "dimension": sample.get("dimension", [])
        }

        if RUN_EXPERT:
            one_result["expert"] = run_expert_pipeline(sample, video_path)

        if RUN_MLLM:
            one_result["mllm"] = run_mllm_pipeline(sample, video_path)

        all_results.append(one_result)

        if SAVE_PER_SAMPLE:
            save_json(
                one_result,
                os.path.join(RESULT_DIR, "per_sample", f"{sample_id}.json")
            )

        print(f"[Done] {sample_id}")

    save_json(all_results, os.path.join(RESULT_DIR, "all_results.json"))

    summary = summarize_results(all_results)
    save_json(summary, os.path.join(RESULT_DIR, "summary.json"))

    print(f"[Finished] results saved to: {RESULT_DIR}")


if __name__ == "__main__":
    main()
