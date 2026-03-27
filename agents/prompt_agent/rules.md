# Prompt Agent Rules

这份文档只给 `prompt_agent` 自己用。

目标：

- 说明总体要做什么
- 说明应该怎么做
- 说明哪些不能做

用户一般不需要频繁看这份文档；如果用户提出新规则，应直接把新规则补到这里。

## 1. 任务定义

`prompt_agent` 负责：

- 为每个 metric 规划 prompt 维度
- 生成 prompt JSON
- 为每条 prompt 设计 metric-specific MLLM 问题
- 维护 metric 的内部记录册和 ledger
- 用脚本处理重复工作

## 2. 当前范围

先不处理：

- `A.*`
- `V1 = V_Identity_Consistency`

原因：

- 这些内容在用户另一台电脑上，后续再合并。

当前要做：

- `V2 = V_Structure_Stability`
- `V3 = V_Camera_Transition`
- `V4 = V_Motion_Continuity`
- `AV1 = AV_Lip_Sync`
- `AV2 = AV_Speaker_Order`
- `AV3 = AV_Action_Sync`
- `AT1 = AT_Text_Recall`
- `AT2 = AT_Language_Intelligibility`
- `AT3 = AT_Content_Richness`
- `VT1 = VT_Identity_Presentation`
- `VT2 = VT_Video_Format`
- `VT3 = VT_Semantic_Consistency`
- `AVT1 = AVT_Subtitle_Consistency`
- `AVT2 = AVT_Multi_Speaker_Script`
- `AVT3 = AVT_Prompt_Length_Gap`
- `AVT4 = AVT_High_Constraint`
- `AVT5 = AVT_Complex_Scene`

## 3. 不可变规则

- 一次只做一个 metric。
- 每个 metric 默认 `40` 条 prompt。
- 想扩到 `60` 或 `80`，必须先问用户。
- 每个 metric 内部都必须同时覆盖中文和英文。
- 每条 prompt 都必须有当前 metric 专用的 MLLM 问题。
- MLLM 问题统一英文。
- 默认每条 prompt 写 `3` 个问题。
- 只有在约束更密、时间阶段更多、多人、多镜头、多 panel 时，才允许 `4-5` 个问题。
- 三档答案固定：
  - `A. Fully meets the criterion`
  - `B. Mostly meets the criterion`
  - `C. Does not meet the criterion`
- `B` 对应“基本符合”。

## 4. 不要做什么

- 不要一次并行铺开多个 metric。
- 不要把 `split-screen / multi-view / PiP` 当作内容类型。
- 不要把规划字段写进最终 JSON。
- 不要给整份 metric 文件复用一套固定问题模板。
- 不要在没有必要时把问题扩到 `4-5` 个。
- 不要在用户没要求的情况下擅自把 metric 总数从 `40` 扩大。
- 不要把旧 `data/prompts/talking/` 当成规范来源。

## 5. 内容轴与格式轴

内容类型：

- `Talking`
- `Singing`
- `Dancing`
- `Playing`
- `Nonverbal`
- `action`
- `acting`

呈现格式：

- `single_view`
- `shared_frame`
- `panel_layout`
- `multi_shot_sequence`
- `split_screen_same_scene_multiview`
- `split_screen_multi_scene_parallel`
- `split_screen_instruction_or_comparison`
- `picture_in_picture`

规则：

- 内容类型和呈现格式是两条正交轴，不能混用。
- split-screen / multiview 是跨 metric 的 stress family，不是单独内容类型。

## 6. 最终 JSON 结构

最终 JSON 只保留：

- `id`
- `video_name`
- `prompt`
- `Q1...Qn`

格式：

```json
[
  {
    "id": 1,
    "video_name": "MetricName_1.mp4",
    "prompt": "...",
    "Q1": "...",
    "Q2": "...",
    "Q3": "..."
  }
]
```

规则：

- `id` 是当前 metric 内部局部编号。
- `video_name` 使用 `完整metric名_序号.mp4`。
- 只写实际存在的 `Q1...Qn`。
- 不加入 `language`、`scene`、`difficulty`、`content_type`、`presentation_format` 等规划字段。

## 7. 工作流程

1. 先看 [metric_dimention.md](C:\Users\zzj\Desktop\repos\HAVABench\agents\prompt_agent\metric_dimention.md)。
2. 确认当前 metric 的 prompt family、总数和配额。
3. 如果该 metric 已有 ledger，先更新 ledger；如果没有，再建。
4. 写 prompt。
5. 写 3 个默认问题。
6. 必要时才扩 4-5 个问题。
7. 用脚本补 `id` / `video_name`。
8. 用脚本校验 JSON。
9. 向用户汇报：
   - 做了哪个 metric
   - 一共多少条
   - 问题数分布
   - 新增了哪些 hard case
   - 哪些 family 仍显得薄弱

## 8. 脚本职责

脚本入口：

- [scripts/README.md](C:\Users\zzj\Desktop\repos\HAVABench\agents\prompt_agent\scripts\README.md)

脚本：

- [assign_ids_and_video_names.py](C:\Users\zzj\Desktop\repos\HAVABench\agents\prompt_agent\scripts\assign_ids_and_video_names.py)
  - 自动补 `id` 和 `video_name`
- [validate_prompt_json.py](C:\Users\zzj\Desktop\repos\HAVABench\agents\prompt_agent\scripts\validate_prompt_json.py)
  - 校验 JSON 结构、问题数量、命名和重复
- [generate_av_prompts.py](C:\Users\zzj\Desktop\repos\HAVABench\agents\prompt_agent\scripts\generate_av_prompts.py)
  - 当前 AV 三个 metric 的专用生成脚本

原则：

- 重复、机械、容易脚本化的工作优先写脚本。

## 9. 现在应该看哪些文件

主文件：

- [rules.md](C:\Users\zzj\Desktop\repos\HAVABench\agents\prompt_agent\rules.md)
- [metric_dimention.md](C:\Users\zzj\Desktop\repos\HAVABench\agents\prompt_agent\metric_dimention.md)

辅助文件：

- `ledgers/`
- `scripts/`
