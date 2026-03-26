# Prompt Agent Benchmark Spec

这份文档是 `prompt_agent` 的权威执行规范。后续 prompt 生成、prompt 类别规划、MLLM 问题设计、脚本使用，都应优先以这里为准。

`docs/3.1-evaluation-metrics.md` 现在只保留为仓库级跳转入口，不再作为主要工作面。

## 1. 当前工作范围

- 当前先不处理 `A.*` 和 `V_Identity_Consistency (V1)`。
- `A.*` 与 `V1` 的 prompt 在用户另一台电脑上，后续等合并时再统一。
- 当前应继续维护和扩展：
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

## 2. 不可变规则

- 一次只完成一个 metric。
- 每个 metric 默认目标为 `40` 条 prompt。
- 如果某个 metric 需要扩到 `60` 或 `80`，必须先问用户。
- 每个 metric 内部都必须同时覆盖中文和英文。
- 每条 prompt 都必须附带当前 metric 专用的 MLLM 问题。
- MLLM 问题统一使用英文。
- MLLM 问题默认 `3` 个。
- 只有在约束更密、时间阶段更多、多人、更复杂镜头结构时，才允许扩到 `4-5` 个。
- 问题风格应偏是与否判断，而不是开放分析题。
- 所有问题统一使用三档答案：
  - `A. Fully meets the criterion`
  - `B. Mostly meets the criterion`
  - `C. Does not meet the criterion`
- `B` 对应“基本符合”。

## 3. 最终 JSON 交付结构

最终 prompt JSON 保持扁平结构，不额外加规划标签：

```json
[
  {
    "id": 1,
    "video_name": "V_Structure_Stability_1.mp4",
    "prompt": "...",
    "Q1": "...",
    "Q2": "...",
    "Q3": "..."
  }
]
```

字段规则：

- `id` 是当前 metric 文件内部的局部数字编号。
- `video_name` 使用 `完整metric名_序号.mp4`。
- 只写实际存在的 `Q1...Qn`，不要补空字段。
- 最终 JSON 不加入 `language`、`scene`、`difficulty`、`content_type`、`presentation_format` 等规划字段。

## 4. 内容类型与呈现格式

### 4.1 内容类型

- `Talking`
- `Singing`
- `Dancing`
- `Playing`
- `Nonverbal`
- `action`
- `acting`

说明：

- `Playing` 同时包含乐器演奏和运动类 play 场景。
- `Nonverbal` 包含人能发出的或制造的非语言声音，例如抽泣、哽咽、喘息、笑、鼓掌、脚步、碰撞声、运动产生的声音。

### 4.2 呈现格式

下面这些不是内容类型，而是正交的视觉呈现格式：

- `single_view`
- `multi_shot_sequence`
- `split_screen_same_scene_multiview`
- `split_screen_multi_scene_parallel`
- `split_screen_instruction_or_comparison`
- `picture_in_picture`

说明：

- `split_screen_same_scene_multiview`
  - 同一场景、同一事件、同一时刻，不同机位方向。
- `split_screen_multi_scene_parallel`
  - 左右或多宫格是不同场景，例如直播连麦、远程采访、双地对谈。
- `split_screen_instruction_or_comparison`
  - 左右承担不同功能，例如讲解和演示、前后对比、角色 A 和角色 B。
- `picture_in_picture`
  - 主画面加小窗，常见于直播、赛事、reaction、评论。

## 5. Prompt 规划必须记录在册

每个 metric 在真正写 JSON 前，都必须先维护一份内部 ledger。

ledger 不进入最终 JSON，但必须记录：

- 中英配额
- 当前 metric 的 prompt family
- 高暴露错误场景
- `content_type` 分布
- `presentation_format` 分布
- 是否有 split-screen / multiview hard cases
- 是否过度使用安全、简单、低信息量样本

统一模板见：

- [prompt_category_ledger_template.md](C:\Users\zzj\Desktop\repos\HAVABench\agents\prompt_agent\prompt_category_ledger_template.md)

当前 metric 的类别总表见：

- [current_metric_registry_zh.md](C:\Users\zzj\Desktop\repos\HAVABench\agents\prompt_agent\current_metric_registry_zh.md)
- [metric_prompt_categories.md](C:\Users\zzj\Desktop\repos\HAVABench\agents\prompt_agent\metric_prompt_categories.md)

## 6. Split-Screen / Multi-View 的放置原则

split-screen / multi-view 不是独立 metric，也不是内容类型，而是一组横跨多 metric 的高价值 stress family。

优先放入：

- `V_Camera_Transition`
- `AV_Speaker_Order`
- `VT_Video_Format`
- `VT_Semantic_Consistency`
- `AVT_Subtitle_Consistency`
- `AVT_Multi_Speaker_Script`
- `AVT_High_Constraint`
- `AVT_Complex_Scene`

在以下 metric 中可少量加入，但只能在确实帮助该 metric 暴露错误时加入：

- `AV_Lip_Sync`
- `AV_Action_Sync`

典型 failure modes：

- 左右并不是同一事件或同一时刻
- 左右虽然分屏，但机位几乎一样
- 左右画面空间朝向相互矛盾
- 分屏边界、同步关系、时间关系不稳定
- panel label、字幕、人名条与对应画面不一致
- 声音或动作归属到了错误 panel

## 7. MLLM 问题写法

- 一般只写 `3` 个问题。
- 三个能问清楚就不要写第四个。
- 如果当前 prompt 同时包含多人、长时序、多镜头、强结构约束，才可以扩成 `4-5` 个。
- 同一条 prompt 的问题之间必须有区分度，不能只是同义改写。
- 问题必须围绕当前 metric 的核心 failure mode，不要滑到其他 metric。

错误示例：

- 同时问“是不是自然”“是不是像真的”“是否合理”，但三句都在问同一个泛问题。

正确示例：

- 先问主要目标是否成立。
- 再问最容易崩的局部点是否成立。
- 再问长时序、多人、切镜、遮挡、分屏等难例下是否仍成立。

## 8. 工作流程

1. 打开 [current_metric_registry_zh.md](C:\Users\zzj\Desktop\repos\HAVABench\agents\prompt_agent\current_metric_registry_zh.md)，确认当前 metric 的目标和 prompt family。
2. 打开 [metric_prompt_categories.md](C:\Users\zzj\Desktop\repos\HAVABench\agents\prompt_agent\metric_prompt_categories.md)，核对英文 family 名。
3. 新建或更新当前 metric 的 ledger。
4. 先规划 family 配额，再写 prompt。
5. 写每条 prompt 对应的 3 个默认问题。
6. 只有在 3 个问题不够时才扩成 4-5 个。
7. 用脚本补 `id` 和 `video_name`。
8. 用脚本做结构校验。
9. 向用户汇报：
   - 完成了哪个 metric
   - 一共多少条
   - 题目数分布
   - 增加了哪些 hard case
   - 哪些 family 仍可能偏少

## 9. 脚本职责

脚本说明入口：

- [scripts/README.md](C:\Users\zzj\Desktop\repos\HAVABench\agents\prompt_agent\scripts\README.md)

当前可复用脚本：

- [assign_ids_and_video_names.py](C:\Users\zzj\Desktop\repos\HAVABench\agents\prompt_agent\scripts\assign_ids_and_video_names.py)
  - 给已有 prompt JSON 自动补 `id` 和 `video_name`
- [validate_prompt_json.py](C:\Users\zzj\Desktop\repos\HAVABench\agents\prompt_agent\scripts\validate_prompt_json.py)
  - 校验 schema、问题数量、命名、重复 prompt、中英分布
- [generate_av_prompts.py](C:\Users\zzj\Desktop\repos\HAVABench\agents\prompt_agent\scripts\generate_av_prompts.py)
  - 生成当前 AV 三个 metric 的试用数据和 ledger

原则：

- 重复、机械、容易脚本化的工作，优先写脚本。
- 例如：
  - 自动补 `id`
  - 自动补 `video_name`
  - 自动校验 question 数量
  - 自动统计 prompt family 或中英配额

## 10. 文档入口说明

当前推荐阅读顺序：

1. [README.md](C:\Users\zzj\Desktop\repos\HAVABench\agents\prompt_agent\README.md)
2. [benchmark_prompt_spec.md](C:\Users\zzj\Desktop\repos\HAVABench\agents\prompt_agent\benchmark_prompt_spec.md)
3. [current_metric_registry_zh.md](C:\Users\zzj\Desktop\repos\HAVABench\agents\prompt_agent\current_metric_registry_zh.md)
4. [metric_prompt_categories.md](C:\Users\zzj\Desktop\repos\HAVABench\agents\prompt_agent\metric_prompt_categories.md)
5. [prompt_category_ledger_template.md](C:\Users\zzj\Desktop\repos\HAVABench\agents\prompt_agent\prompt_category_ledger_template.md)
6. [scripts/README.md](C:\Users\zzj\Desktop\repos\HAVABench\agents\prompt_agent\scripts\README.md)
