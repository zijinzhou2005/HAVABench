# Data Layout

Tracked in this repository:

- `prompts/<dim>/<MetricId>.json`: 20 prompt packages with 1,328 samples.
  Each sample includes the generation prompt, `image_prompt`, judge questions
  `Q1...Qn`, and relative `video_path` / `image_path`.
- `metric_registry.json`, `evaluator_routes_v1.json`, `prompt_tag.json`:
  metric definitions and evaluator policies.

Not tracked in git:

- `image/<sample.image_path>`: TI2V reference images (PNG), hosted on ModelScope
  (`https://modelscope.cn/datasets/zijin2005/HAVABench`, `image/` folder).
  Example: `data/image/VT/VT2_Scene_Motion_Ability_TI2V/VT2_001.png`
- `videos/<video_model_name>/<sample.video_path>`: your generated videos (MP4);
  generate them from the prompts and place them under this layout.
  Example: `data/videos/my_model/A/A1_Speech_Naturalness/A1_001.mp4`

The evaluator resolves each sample's expected video as:

1. `<video-root>/<video-model-name>/<sample.video_path>` (official layout)
2. fallback: `<video-root>/<video-model-name>/<basename of video_path>`
3. fallback: `<video-root>/<video-model-name>/<metric>_<id>.mp4`

For `src/evaluate.py` you can also pass `--video-dir PATH` to point directly
at a directory of videos.
