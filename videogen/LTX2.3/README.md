# LTX2.3

这是当前要接入的具体视频模型目录。

如果你现在只是为了复现 `LTX2.3`，那就直接用这个目录，不需要先管统一接口。

## 建议目录

```text
videogen/
  LTX2.3/
    README.md
    generate_from_json.py
    infer_one.py
    repo/              # 随仓库提交的上游源码快照；不含上游 .git 和 docs/_static 大素材
    manifests/         # 任务清单，默认不进 Git
    runs/              # 运行日志，默认不进 Git
```

## Clone 时注意什么

- 仓库里现在已经带了一份可运行的 `repo/` 源码快照，服务器 `pull` 后即可直接用
- 如果你要手动更新到上游新版本，也是在 `videogen/LTX2.3/repo/` 这个目录同步
- 不要 clone 到仓库根目录
- 不要把上游 `.git` 历史、权重、cache、`docs/_static` 演示素材、生成视频提交进这个 benchmark 仓库
- 最好固定一个 commit 或 tag，后面复现更稳
- 生成结果直接落到 `data/videos/<model_name>/<metric>_<id>.mp4`

示例：

```bash
git clone <official-ltx23-repo-url> /tmp/LTX-Video
rsync -a --delete --exclude .git --exclude docs/_static /tmp/LTX-Video/ videogen/LTX2.3/repo/
```

## 上游最少需要改什么

官方仓库的真实入口是：

```bash
python videogen/LTX2.3/repo/inference.py ...
```

但它的 `--output_path` 是“输出目录”，不是最终文件路径，而且它会自己生成文件名。

所以 benchmark 这边已经提供了一个薄包装：

```bash
python videogen/LTX2.3/infer_one.py ...
```

它会：

- 调官方 `repo/inference.py`
- 在临时目录里生成视频
- 再把结果重命名成 benchmark 需要的固定文件名

因此当前不需要你再去上游 repo 里手改 `infer_hava.py`。

如果你后面确实想直接改上游，也只需要让它支持：

```bash
python infer_hava.py \
  --prompt "..." \
  --output /abs/path/to/out.mp4 \
  --seed 1001 \
  --width 768 \
  --height 512 \
  --num-frames 97 \
  --fps 24 \
  --guidance-scale 3.5 \
  --num-inference-steps 40
```

就够了。不要把 prompt JSON 解析逻辑塞进上游 repo，JSON 解析留在 benchmark 这边。

## 批量脚本

```bash
python videogen/LTX2.3/generate_from_json.py --target AVT_High_Constraint
```

这条命令默认先写 manifest，不会真的跑模型。

真跑时加：

```bash
python videogen/LTX2.3/generate_from_json.py \
  --target AVT_High_Constraint \
  --run \
  --entry-script videogen/LTX2.3/infer_one.py
```

默认推荐的 pipeline config 是官方 README 里给的：

```text
configs/ltxv-13b-0.9.8-distilled.yaml
```

如果你服务器上用的是别的 config，可以透传给 wrapper：

```bash
python videogen/LTX2.3/generate_from_json.py \
  --target AVT_High_Constraint \
  --run \
  --extra-arg=--pipeline-config \
  --extra-arg=configs/ltxv-2b-0.9.8-distilled.yaml
```

如果你服务器上实际跑通的是官方 module 入口，例如：

```bash
python -m ltx_pipelines.ti2vid_two_stages \
  --checkpoint-path path/to/checkpoint.safetensors \
  --distilled-lora path/to/distilled_lora.safetensors 0.8 \
  --spatial-upsampler-path path/to/upsampler.safetensors \
  --gemma-root path/to/gemma \
  --prompt "A beautiful sunset over the ocean" \
  --output-path output.mp4
```

那就直接用 benchmark 这边的 8 卡入口透传成批量任务：

```bash
python videogen/LTX2.3/launch_8gpu.py \
  --python-bin /你的/LTX环境/python \
  --label smoke16 \
  --target AT_Content_Richness \
  --pipeline-module ltx_pipelines.ti2vid_two_stages \
  --checkpoint-path /path/to/checkpoint.safetensors \
  --distilled-lora-path /path/to/distilled_lora.safetensors \
  --distilled-lora-scale 0.8 \
  --spatial-upsampler-path /path/to/upsampler.safetensors \
  --gemma-root /path/to/gemma \
  --video-dir /你的/HAVABench/data/videos/ltx23 \
  --limit 16
```

这条模式下不会调用 `repo/inference.py`，而是直接跑你环境里已经可用的 `python -m ltx_pipelines.ti2vid_two_stages`。

## LTX 源码目录

默认只在两种情况下自动找到 LTX 源码目录：

- 你本地真的有 `videogen/LTX2.3/repo/`
- 你提前设置了环境变量 `LTX23_ROOT=/abs/path/to/LTX-Video`

否则就需要显式传：

```bash
--ltx-root /abs/path/to/LTX-Video
```

如果你走的是默认 wrapper `infer_one.py`，现在只传一次 `--ltx-root` 就够了，不需要再额外手写 `--repo-root`。

## 8 卡并行

默认推荐就是 8 卡并行，不再建议你手工单卡跑。

最简单的正式入口：

```bash
python videogen/LTX2.3/launch_8gpu.py \
  --label at_content_richness \
  --prompt-root /你的/HAVABench/data/prompts \
  --target AT_Content_Richness \
  --ltx-root /你的/LTX-Video \
  --video-dir /你的/输出文件夹
```

这条命令会：

- 自动起 `8` 个独立进程
- 默认绑定 `0,1,2,3,4,5,6,7` 这 8 张卡
- 自动把任务分成 `8` 份
- 每张卡只处理自己的 shard
- 日志写到 `videogen/LTX2.3/runs/<timestamp>__<label>/gpu*.log`
- 如果某张卡失败，launcher 会直接把该 `gpu*.log` 的末尾报错打印到终端，不用再手动翻日志

如果你要跑整个维度，比如 `AT`：

```bash
python videogen/LTX2.3/launch_8gpu.py \
  --label at_all \
  --prompt-root /你的/HAVABench/data/prompts \
  -AT \
  --ltx-root /你的/LTX-Video \
  --video-dir /你的/输出文件夹
```

如果你只想先试前 `16` 条：

```bash
python videogen/LTX2.3/launch_8gpu.py \
  --label smoke16 \
  --prompt-root /你的/HAVABench/data/prompts \
  --target AT_Content_Richness \
  --ltx-root /你的/LTX-Video \
  --video-dir /你的/输出文件夹 \
  --limit 16
```

如果你的 GPU 编号不是 `0-7`，可以自己指定：

```bash
python videogen/LTX2.3/launch_8gpu.py \
  --gpus 2,3,4,5,6,7,8,9 \
  --label custom_gpus \
  --prompt-root /你的/HAVABench/data/prompts \
  --target AT_Content_Richness \
  --ltx-root /你的/LTX-Video \
  --video-dir /你的/输出文件夹
```

底层分片参数如果你想自己手动控制，也可以直接用：

```bash
CUDA_VISIBLE_DEVICES=0 python videogen/LTX2.3/generate_from_json.py \
  --run \
  --target AT_Content_Richness \
  --ltx-root /你的/LTX-Video \
  --video-dir /你的/输出文件夹 \
  --num-shards 8 \
  --shard-index 0 \
  --worker-label gpu0
```

其余卡把 `CUDA_VISIBLE_DEVICES` 和 `--shard-index` 分别改成 `1..7` 即可。
