# Expert Model Server Quickstart

这个文档给云服务器上的 Codex/agent 使用。当前版本先把最可靠、最容易复现的专家模型跑起来：ASR、OCR、DNSMOS/NISQA 和 InsightFace。所有专家模型都只作为辅助诊断；正式 benchmark 分数仍以 MLLM-as-judge 为主。

## 当前已接入的专家模型

| Metric | Expert | 作用 | 输出位置 |
| --- | --- | --- | --- |
| A1 Speech Quality and Intelligibility | DNSMOS | 语音质量、噪声、整体可听性 | `expert.results.a1_speech_quality_dnsmos` |
| A1 Speech Quality and Intelligibility | Whisper ASR | 检查指定台词是否能被识别出来 | `expert.results.asr_spoken_text_aux` |
| AT1 Text Recall | Whisper ASR + WER/CER/keyword recall | 检查 prompt 指定文本是否被准确说出 | `expert.results.asr_text_recall` |
| AT2 Language Intelligibility | Whisper ASR language detection | 辅助检查目标语言和可懂度 | `expert.results.asr_language_intelligibility_aux` |
| AT3 Contextual Speech Appropriateness | Whisper ASR transcript | 导出转写，辅助人工/MLLM 看说了什么 | `expert.results.asr_transcript_aux` |
| V1 Visual Temporal Consistency | InsightFace | 主体人脸跨帧一致性 | `expert.results.insightface_face_consistency` |
| AVT1 In-Video Text Consistency | PaddleOCR + ASR | 可见文字是否可读、是否匹配指定文本；同时检查语音文本 | `expert.results.ocr_visible_text` |
| AVT4 Dense Prompt Compliance | PaddleOCR + ASR | 高密度 prompt 中可自动核对的文字/语音约束 | `expert.results.ocr_visible_text_aux` |
| AVT5 UI Screen Layout Reconstruction | PaddleOCR | UI、屏幕、弹幕、仪表盘等文字可读性 | `expert.results.ocr_ui_text_aux` |

暂时没有强行接入 AV1/AV2/AV3 的专家模型。SyncNet、active speaker detection、动作-声音 onset 这些管线更长，容易因为嘴部不可见、多人遮挡、动作 ROI 不确定而产生假分数，建议第二轮在小样本上单独验证后再放进主评测。

## 安装环境

建议单独建一个专家模型环境，不要直接污染 MLLM/vLLM 服务环境。

```bash
conda create -n havabench-expert python=3.10 -y
conda activate havabench-expert
python -m pip install --upgrade pip

# 根据服务器 CUDA 版本选择 PyTorch wheel。下面是 CUDA 12.8 示例。
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# 安装 HAVABench 基础包和专家模型包。
python -m pip install -r requirements-expert-server.txt
```

PaddleOCR 需要 PaddlePaddle。根据云服务器 CUDA 版本安装对应 wheel，例如 CUDA 12.6：

```bash
python -m pip install paddlepaddle-gpu -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
```

如果服务器没有 GPU 或 PaddlePaddle GPU 不好装，可以先用 CPU 跑 OCR：

```bash
python src/evaluate.py --target AVT1_In_Video_Text_Consistency --video-model-name <model> --run-expert --no-run-mllm --no-ocr-gpu --limit 2
```

如果 Whisper 没有可用 GPU，可以把 ASR 也切到 CPU：

```bash
python src/evaluate.py --target AT1_Text_Recall --video-model-name <model> --run-expert --no-run-mllm --asr-device cpu --no-asr-fp16 --limit 2
```

系统还需要能调用 `ffmpeg`，因为评测会从视频里抽音频。

## 专家模型资产

默认专家模型缓存目录：

```text
models/expert_model
```

InsightFace 的 `buffalo_l` 建议提前解压到：

```text
models/expert_model/insightface/models/buffalo_l/
```

NISQA 默认关闭。要额外跑 NISQA/NISQA-TTS，可以加 `--run-nisqa`；代码会尝试把 NISQA repo 和权重放进 `models/expert_model`。如果自动下载失败，就手动设置：

```bash
python src/evaluate.py \
  --target A1_Speech_Naturalness \
  --video-model-name <model> \
  --run-expert --no-run-mllm \
  --run-nisqa \
  --nisqa-repo-dir /path/to/NISQA \
  --nisqa-quality-model-path /path/to/NISQA/weights/nisqa.tar \
  --nisqa-tts-model-path /path/to/NISQA/weights/nisqa_tts.tar
```

## 快速测试命令

先用 `--limit 2` 跑通流程，确认路径、依赖和输出格式都正常。

```bash
# A1: DNSMOS + ASR，NISQA 默认不跑。
python src/evaluate.py \
  --target A1_Speech_Naturalness \
  --video-model-name <model> \
  --run-expert --no-run-mllm \
  --asr-model small \
  --limit 2

# AT1: ASR 文本召回。
python src/evaluate.py \
  --target AT1_Text_Recall \
  --video-model-name <model> \
  --run-expert --no-run-mllm \
  --asr-model small \
  --limit 2

# AVT1: OCR 视频内文字 + ASR。
python src/evaluate.py \
  --target AVT1_In_Video_Text_Consistency \
  --video-model-name <model> \
  --run-expert --no-run-mllm \
  --ocr-lang ch \
  --ocr-max-frames 8 \
  --limit 2

# V1: InsightFace 人脸一致性。
python src/evaluate.py \
  --target V1_Visual_Temporal_Consistency \
  --video-model-name <model> \
  --run-expert --no-run-mllm \
  --limit 2
```

默认视频目录是：

```text
data/videos/<model>/
```

如果服务器视频放在别处，可以直接指定：

```bash
python src/evaluate.py --target AT1_Text_Recall --video-dir /path/to/generated/videos --run-expert --no-run-mllm --limit 2
```

输出目录格式：

```text
outputs/<model>/expert/<target>/<run_name>/
```

重点看：

```text
all_results.json
per_sample/*.json
summary.json
```

## 输出解释

每个 expert runner 都会返回：

- `status`: `ok`、`error`、`skipped_*` 或 `partial_error`。
- `raw`: 模型原始输出或中间结果。
- `normalized_100`: 转成 0-100 的辅助分数。
- `paper_report`: 之后可以直接汇总到论文表格或附录的字段。

ASR 和 OCR 是辅助信号，不是最终裁判。比如 AT1 可以比较依赖 ASR，但 AT3/AVT4 这种语义和复杂约束仍然要以 MLLM 判断为主。
