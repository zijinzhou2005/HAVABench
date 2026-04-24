# 工作日志（Codex）

本文件用于同时记录四类信息：
- 用户当前和长期的要求
- Codex 已执行的工作
- 对项目现状的理解
- 方便新 agent 快速接手的上下文

## 新 Agent 快速上手

### 项目理解
- `HAVABench` 当前看起来是一个多模态评测/基准仓库，关注音频质量、视频质量、音视频对齐、音文对齐、视文对齐，以及音视频文联合对齐。
- 现有 prompt 数据主要放在 `data/prompts/` 下，目录已经按维度拆分为 `A`、`AT`、`AV`、`AVT`、`V`、`VT`，另有 `talking/` 目录保存一批现成 talking prompt 数据。
- `agents/` 现在是 agent 相关工作的统一入口，规则、交接、脚本、ledger、模板都应直接归档在这里，不再保留额外的 agent 中间层目录。
- 当前核心评测入口是 `src/evaluate.py`：
- 它默认读取 `data/prompts/prompt_all.json`。
- 它默认读取 `videos/LTX2/LTX2_prompt_all/` 下的视频。
- 它将结果写到 `outputs/<模型目录>/<视频目录>/`。
- 当前 `RUN_EXPERT=True`、`RUN_MLLM=False`。
- 当前真正实现的 expert 只有音频侧 DNSMOS；`V`、`AV`、`AT`、`VT` 的 expert 函数仍是空壳。
- 仓库根目录的 `README.md` 目前是空文件，因此新 agent 不应依赖它理解项目，应优先看 `agents/README.md`、`agents/规则.md`、本文件、`src/evaluate.py`、`data/prompts/`。
- `scripts/show_repo_structure.py` 用于快速打印仓库结构。
- `scripts/add_metric_questions.py` 用于把问题写入某个 metric 对应的 JSON 文件；脚本按文件名推断 metric，并会覆盖写回 `Q1`、`Q2` 等字段。
- 当前工作树不是干净状态，存在用户自己的未提交修改；处理任务时不要回滚无关改动。

### 当前 Prompt 结构约定
- metric prompt JSON 采用扁平结构，而不是嵌套结构。
- 单条数据的目标格式如下：

```json
[
  {
    "prompt": "...",
    "Q1": "...",
    "Q2": "...",
    "Q3": "..."
  }
]
```

- `prompt` 与 `Q1`、`Q2`、`Q3` 等字段必须并列。
- 不要再写成 `Q1: { metric, question_id, question_name, prompt }` 这种嵌套对象格式。
- 当用户给出新的问题集时，旧问题应被覆盖，不要保留旧题后叠加。
- metric 名称以当前文件名为准；命名变更后，脚本和生成逻辑都要同步更新。

### 当前已知进展
- `data/prompts/A/AT/AV/AVT/V/VT/` 已建立对应维度目录。
- 多个 metric JSON 文件已创建，其中不少仍是空数组占位，后续需要继续填充 prompt 和问题。
- 当前已明确处理过的音频 metric 相关逻辑集中在 `scripts/add_metric_questions.py`。
- 最近一次用户明确要求将 `A_Speech_Naturalness` 改名为 `A_Speech_Naturalness_Artifact`，并用新的五个问题覆盖原问题。

## 用户要求 / 协作约束
- 每次开始工作前，先阅读 `agents/WORK_LOG.md`，熟悉当前上下文。
- 每次完成工作后，把“用户要求”“我做的事情”“结果/产出”补记到 `agents/WORK_LOG.md`。
- `agents/WORK_LOG.md` 不只记录流水账，还要记录项目理解、当前状态、对新 agent 有帮助的信息。
- 仓库级通用脚本放在 `scripts/`；agent 工作流专用脚本统一放在 `agents/code/`。
- agent 相关的规则文档、工作交接、代码脚本、台账、模板统一放在 `agents/` 下，不要再保留或新建 `prompt_agent` 这类中间目录。
- 用户对 prompt JSON 的要求是扁平结构：`prompt` 与 `Q1/Q2/...` 并列。
- 用户给了新问题时，要覆盖原来的问题，不做保留合并。
- 如果用户修改了 metric 名称，要以新名称为准更新脚本和目标文件。
- 回答和实现都要尽量直接，不要把简单需求做得过于复杂。

## 记录模板

```text
## [日期 时间]
- 用户要求：
- 我做的事情：
- 结果/产出：
```

## 最近工作

## [2026-03-23]
- 用户要求：读取 `data/prompts` 目录，并按音频/视频/跨模态维度在对应文件夹下新建 JSON 文件。
- 我做的事情：查看了 `data/prompts/` 的目录结构；确认 `A`、`AT`、`AV`、`AVT`、`V`、`VT` 目录为空后，在这些目录下新建了对应 metric 的 JSON 文件，初始内容统一写为 `[]`。
- 结果/产出：仓库现在具备按维度拆分的 prompt 文件框架，后续可以逐个 metric 继续填充内容。

## [2026-03-24]
- 用户要求：写一个脚本，把 5 个问题添加到 `A_Speech_Naturalness.json` 的每个 prompt 下，问题命名为 `Q1`、`Q2` 等，并要求所有脚本都放在 `scripts/` 目录。
- 我做的事情：新增 `scripts/add_metric_questions.py`；脚本初版按文件名推断 metric，并把问题写入每个 prompt 项目中。
- 结果/产出：形成了一个可重复执行的批量写题脚本，为后续其他 metric 复用提供基础。

## [2026-03-24]
- 用户要求：不要嵌套结构，`prompt` 和 `Q1`、`Q2` 这些字段要并列。
- 我做的事情：修改 `scripts/add_metric_questions.py` 的输出结构，使其只保留顶层 `prompt`，并在同级写入字符串形式的 `Q1` 到 `Q5`；随后重跑目标 JSON。
- 结果/产出：metric prompt 文件现已采用扁平结构，符合用户要求。

## [2026-03-24]
- 用户要求：将 metric 改名为 `A_Speech_Naturalness_Artifact`，并提供新的 5 个问题，要求覆盖原来的问题。
- 我做的事情：把 `scripts/add_metric_questions.py` 的题库更新为新 metric；对 `data/prompts/A/A_Speech_Naturalness_Artifact.json` 重新执行脚本，覆盖原有 `Q1` 到 `Q5`。
- 结果/产出：`A_Speech_Naturalness_Artifact.json` 现已使用新的五个问题，且为覆盖写入，不保留旧问题。

## [2026-03-24]
- 用户要求：在 `WORK_LOG.md` 中记录我对这个项目的工作、我对这个项目的理解，并新建一个分区记录用户对我的要求，方便新的 agent 马上上手。
- 我做的事情：重构 `WORK_LOG.md`，新增“项目理解”“用户要求/协作约束”“最近工作”等分区，并把当前项目状态与 prompt 结构约定写入。
- 结果/产出：新的 agent 可以先读本文件快速了解项目、当前改动和用户偏好，再继续后续工作。

## 历史日志

## [2026-03-05]
- 用户要求：建立一个工作日志，记录我每次干的事情和你的要求。
- 我做的事情：新建 `WORK_LOG.md`，定义统一记录格式，并写入首条日志。
- 结果/产出：后续每次会话都可在本文件追加记录。

## [2026-03-05]
- 用户要求：创建一个新的 conda 环境，名称 `HAVABench`，Python 版本 `3.10`。
- 我做的事情：执行 `conda create -n HAVABench python=3.10 -y` 创建环境；随后执行 `conda run -n HAVABench python --version` 验证版本。
- 结果/产出：环境创建成功，Python 版本为 `3.10.19`。

## [2026-03-14]
- 用户要求：展示代码库结构，写一个代码展示。
- 我做的事情：先查看仓库目录结构与关键文件；新增脚本 `scripts/show_repo_structure.py`，用于从仓库根目录打印目录树结构，默认忽略 `.git`、缓存目录等噪音；执行该脚本验证输出。
- 结果/产出：可以通过 `python scripts/show_repo_structure.py` 查看当前仓库结构，便于快速熟悉项目布局。

## [2026-03-14]
- 用户要求：以后我做的事情都要写入 `WORK_LOG.md`，要记录写的代码以及它们的作用；每次工作前先读 `WORK_LOG.md` 熟悉上下文；`WORK_LOG.md` 也可以记录一些关键信息，例如当前目标和上下文。
- 我做的事情：阅读现有 `WORK_LOG.md`，确认记录格式；将这条协作约定补充记录到日志中，作为后续工作的默认流程约束。
- 结果/产出：后续工作流程约定为：1. 每次开始前先阅读 `WORK_LOG.md`；2. 每次完成工作后追加记录；3. 记录内容除用户要求与执行动作外，还应包含新增代码文件/改动内容及其作用，以及必要的上下文信息。

## [2026-03-24]
- 用户要求：调整 `.gitignore`，不要上传 `WORK_LOG.md` 和 `scripts/`。
- 我做的事情：更新 `.gitignore`，加入 `scripts/` 忽略规则；同时准备把已被 Git 跟踪的 `WORK_LOG.md` 与 `scripts/` 从索引中移除，以避免后续提交继续带上这些文件。
- 结果/产出：后续本地仍保留 `WORK_LOG.md` 和 `scripts/`，但 Git 不再跟踪它们。

## [2026-03-24]
- 用户要求：修改 `evaluate.py`，支持把 prompt 按 metric/dimension 分开存放，但视频可以混放在同一个文件夹里，通过 `<metric>_<id>.mp4` 命名区分；并支持通过 `-metric`、`-A`、`-AT`、`-all` 选择评估范围。
- 我做的事情：重构 `src/evaluate.py`，加入 CLI；支持发现 `data/prompts/` 下的各维度 metric 文件；支持 `-all`、维度级 flag 和 metric 级 flag；默认从 `data/videos/<model_name>` 读视频，也支持 `--video-dir` 指向任意视频目录；视频查找改为只按 `<metric>_<id>.mp4` 或 `.MP4` 命名；同时把音频依赖改为懒加载，保证 `-h` 在未安装 `torchaudio` 时也能正常显示。
- 结果/产出：`evaluate.py` 现在更接近可复现 benchmark 入口。用户只需要准备 prompt JSON、把视频按命名规则放进指定目录，然后用 selector 选择 `all` / dimension / metric 即可开始评估。

## [2026-03-24]
- 用户要求：给 `data/prompts/A` 下的 `.json` 文件补上 `id` 和视频名字。
- 我做的事情：批量更新了 `A_Special_Audio.json`、`A_Speech_Naturalness_Artifact.json`、`A_Timbre_Correctness.json`；为每条样本补顺序 `id`，并新增 `video_name` 字段，格式统一为 `<metric>_<id>.mp4`。
- 结果/产出：A 目录下的 prompt 数据现在已经和 `evaluate.py` 的视频查找规则对齐，可直接按文件名匹配视频。数量分别为：`A_Special_Audio=56`，`A_Speech_Naturalness_Artifact=40`，`A_Timbre_Correctness=49`。

## [2026-03-27]
- 用户要求：把本地仓库和 GitHub 上另一台电脑同步后的改动合并起来，并更新 GitHub。
- 我做的事情：先确认本地 `master` 落后 `origin/master` 2 个 commit，且本地未提交改动与远端改动文件不重叠；随后执行 `git pull --ff-only origin master` 快进同步远端，再将本地对 `src/evaluate.py`、`data/prompts/A/*.json`、`data/prompts/V/V_Identity_Consistency.json` 的改动提交为 `b21293e`，最后推送到 `origin/master`。
- 结果/产出：本地与 GitHub 已经合并完成，并成功将最新本地改动推送到远端。当前远端最新提交为 `b21293e` (`Refine evaluation CLI and prompt sample IDs`)。

## [2026-03-27]
- 用户要求：读取 `agents/prompt_agent`，把本地 agent 文档重新整理；不要再有 `prompt_agent`，而是把所有 agent 相关内容统一收口到 `agents/` 下，并且结构要更有规则。
- 我做的事情：检查了旧的 `agents/prompt_agent/` 文档、脚本、ledger 和模板；将可复用脚本移动到 `agents/code/`，将 ledger 移动到 `agents/ledgers/`，将模板移动到 `agents/templates/`，并把维度规划文件改为 `agents/metric_dimension.md`；同时重写 `agents/README.md`、`agents/规则.md`、`agents/工作内容.md`，把目录职责、阅读顺序和维护规则固定下来；最后更新 `docs/3.1-evaluation-metrics.md`，让仓库级入口只指向新的 `agents/` 结构。
- 结果/产出：`agents/` 现在成为唯一的 agent 工作入口，仓库内已没有 `prompt_agent` 或 `metric_dimention` 的残留引用；新 agent 可以直接从 `agents/README.md`、`agents/规则.md`、`agents/工作内容.md` 开始接手。

## [2026-03-27]
- 用户要求：`agents/` 文件夹后续要上传；`WORK_LOG` 继续保留用于问题溯源，并恢复 Git 跟踪，同时也放到 `agents/` 目录里。
- 我做的事情：将仓库根目录下的 `WORK_LOG.md` 移动到 `agents/WORK_LOG.md`；从 `.gitignore` 中移除对 `WORK_LOG.md` 的忽略；同步更新 `agents/README.md`、`agents/规则.md`、`agents/工作内容.md`，把 `WORK_LOG.md` 纳入正式入口、阅读顺序和工作流。
- 结果/产出：`agents/WORK_LOG.md` 现在是仓库内正式跟踪的 agent 工作日志文件，后续会跟 `agents/` 一起上传并用于跨机器溯源。

## [2026-03-27]
- 用户要求：将这次 `agents/` 重组和 `WORK_LOG` 迁移正式提交并推送到 GitHub。
- 我做的事情：整理并暂存 `agents/` 目录重组、仓库级入口文档更新、`.gitignore` 调整以及 `agents/WORK_LOG.md` 跟踪恢复；提交时排除 `.vscode/settings.json` 这类无关本地配置。
- 结果/产出：本次 `agents/` 结构化整理已形成独立提交，可直接同步到远端仓库。

## [2026-03-27]
- 用户要求：盘点哪些 `prompt.json` 还没完成，并且先做规划，再把剩余 prompt 全部补齐。
- 我做的事情：先盘点 `data/prompts/` 下所有非 `talking/` metric 文件，确认空文件集中在 `VT` 和 `AVT`，同时 `V_Identity_Consistency` 只有 `38` 条且缺 `id/video_name`；随后补充 `agents/metric_dimension.md` 的完成状态与 family 规划，新增脚本 `agents/code/generate_remaining_prompts.py`，统一生成 `V_Identity_Consistency`、全部 `VT`、全部 `AVT` 的最终 JSON 和 ledger；最后用 `agents/code/validate_prompt_json.py` 对这 `9` 个文件逐个校验，并同步更新 `agents/工作内容.md`、`agents/规则.md`、`agents/code/README.md`。
- 结果/产出：当前 `V / AT / AV / VT / AVT` 主体 metric prompt JSON 已全部非空并收口到扁平结构；新补齐的 `9` 个文件全部为 `40` 条、`20` 中文 + `20` 英文、`Q1-Q3` 连续、`id/video_name` 合法，并新增了对应 ledger 供后续 agent 追踪覆盖情况。

## [2026-03-27]
- 用户要求：重写 `agents/metric_dimension.md`，不要再用偏工程内部的 family 记录方式，而是先按六个维度排开，再写每个 metric 实际测了哪些类型的 prompt，例如单人镜头、职业身份、镜头变换、乐器、情绪化表演等用户可直接理解的类别。
- 我做的事情：通读当前 `A / V / AV / AT / VT / AVT` 的 prompt JSON 和 ledger，尤其补看了 `A` 维度三个文件的具体 prompt 文本；随后将 `agents/metric_dimension.md` 整份重写为“六个维度总览”，每个 metric 都改成统一结构：总数、语言、这个 metric 在测什么、当前 prompt 类别与条数。
- 结果/产出：新的 `agents/metric_dimension.md` 现在更像 prompt 地图而不是 planning 草稿，打开就能直接看出每个 metric 下面到底是哪些类型的样本、各有多少条，适合用户快速浏览和后续继续扩展。

## [2026-03-27]
- 用户要求：不要只看汇总文档，而是直接检查每个维度目录下的 `metric.json`；同时总结当前 benchmark 一共包含哪些视频类型，并关注是否覆盖了乐器、表演、情绪表达、新闻联播、分屏/多视角、四人视频聊天、运动等场景。
- 我做的事情：直接审查了 `data/prompts/A|AT|AV|AVT|V|VT/*.json` 的实际 prompt 文本，而不是只依赖 `agents/metric_dimension.md`；对全部 `21` 个 metric 文件做了关键词统计和人工抽查，并额外定向检索了“分屏 / 画中画 / 两个视角 / 三分屏 / 运动 / 网球 / 乒乓 / 篮球 / 足球 / 羽毛球 / 四分屏 / 2x2 / 四人视频聊天”等场景。
- 结果/产出：确认当前 prompt 覆盖的主要视频类型包括单人对镜表达、访谈/对话/会议、新闻/天气/记者连线、教学/课堂/演示、居家/厨房/Vlog、舞台演唱、乐器演奏、舞蹈、运动球类、情绪化表达、分屏/双机位/画中画、远程连线/多人同屏、广告包装、非语言动作与物体交互；同时确认两个明确缺口：1. 目前没有显式的 `2x2` / 四分屏 / 四人视频聊天样本；2. 运动类样本已有但总体偏少，主要集中在 `AV_Action_Sync`、`V_Motion_Continuity`、`V_Camera_Transition`、`VT_Video_Format`，后续适合继续扩充。

## [2026-03-27]
- 用户要求：既然已经确认缺口，就直接扩充，不必再逐项申请；数量不必强行保持整十。
- 我做的事情：新增脚本 `agents/code/expand_prompt_coverage.py`，按可重复执行的方式扩充现有 metric，而不是重新生成整份文件；脚本直接复用同一 metric 内已经存在的 `Q1-Q3` 模板，并对需要更细问题的 `V_Motion_Continuity`、`V_Camera_Transition` 写入定制问题。随后用该脚本扩充了 `V_Camera_Transition`、`V_Motion_Continuity`、`AV_Speaker_Order`、`AV_Action_Sync`、`VT_Video_Format`、`VT_Semantic_Consistency`、`AVT_Multi_Speaker_Script`、`AVT_High_Constraint`、`AVT_Complex_Scene`，重点补了四分屏 / `2x2` 视频聊天、双现场直播、主画面+回放窗、更多运动音画同步、以及更强的情绪表演动作链。
- 结果/产出：扩充后的计数分别为 `V_Camera_Transition=44`、`V_Motion_Continuity=44`、`AV_Speaker_Order=44`、`AV_Action_Sync=46`、`VT_Video_Format=46`、`VT_Semantic_Consistency=44`、`AVT_Multi_Speaker_Script=46`、`AVT_High_Constraint=46`、`AVT_Complex_Scene=46`；所有相关 JSON 已重排 `id` 和 `video_name`，并已同步更新 `agents/metric_dimension.md`、对应 ledger、`agents/code/README.md` 与 `agents/工作内容.md`。

## [2026-03-27]
- 用户要求：先把评测入口重构好，不要把所有逻辑都继续堆在 `src/evaluate.py`；评测要同时支持 parser 选维度/metric、按官方 `video_name` 命名找视频、后续接专家模型，以及调用云端部署的 `Qwen3-Omni`。
- 我做的事情：将 `src/evaluate.py` 重构为入口总控；新增 `src/eval_lib/`，拆出 `common.py`、`discovery.py`、`video_io.py`、`expert_registry.py`、`summary.py`、`mllm_qwen.py` 和 `experts/dnsmos.py`；把 prompt 发现、样本加载、视频定位、按 metric 注册 expert、Qwen HTTP 调用、结果汇总改成独立模块；其中 expert registry 目前只显式注册了 `A_Special_Audio`、`A_Speech_Naturalness_Artifact`、`A_Timbre_Correctness` 的 `DNSMOS`，MLLM 改为读取 prompt JSON 里的 `Q1...Qn` 顺序逐题评测；同时保留原有 `-A/-AT/-metric/-all` 选择方式，并新增 `--mllm-base-url`、`--mllm-model` 等参数，把输出目录改成 `outputs/<video_model>/<judge_label>/<targets>/`，避免不同 judge 结果互相覆盖。
- 结果/产出：新的评测入口已经具备“入口脚本 + 功能模块”的结构，`python3 -m py_compile src/evaluate.py src/eval_lib/*.py src/eval_lib/experts/*.py` 通过，`python3 src/evaluate.py -h` 正常，且用 `--no-run-expert --no-run-mllm --target AT_Text_Recall` 做了一次缺视频 smoke test，主流程可以正常发现样本、解析 target、落盘 `run_config/all_results/summary`。

## [2026-03-28]
- 用户要求：查看 `A_Speech_Naturalness_Artifact` 的 prompt 类别；为该 metric 写一个专门的 `.md` 评测规范；采用更严谨的方案，用 `NISQA-TTS + NISQA + DNSMOS` 组合出百分制分数；并把 `A` 维度“评测模型只能看到音频”写成硬规则，先打通一条 pipeline，等后续再提供真实视频。
- 我做的事情：通读了 `data/prompts/A/A_Speech_Naturalness_Artifact.json` 的 `40` 条 prompt，确认覆盖自我介绍、课堂讲解、办公室沟通、街采、情绪化安慰/劝说、电影评论、结构化长回答、轻环境噪声、远场和边走边说等自然语音场景；新增 `agents/A_dimension_evaluation.md`，把 `A` 维度 audio-only 规则、`A_Speech_Naturalness_Artifact` 的三模型组合、百分制换算、子分数与论文汇报口径固定下来；代码侧新增 `src/eval_lib/scoring.py`、`src/eval_lib/experts/nisqa.py`、`src/eval_lib/experts/a_speech_naturalness_artifact.py`，把该 metric 的 expert pipeline 改成 `NISQA-TTS naturalness + NISQA(noisiness/coloration/discontinuity) + DNSMOS p808`，并按文档公式计算 `naturalness_100 / artifact_100 / dnsmos_quality_100 / final_score_100`；同时改造 `video_io.py` 和 `mllm_qwen.py`，让 `A` 维度自动从视频抽取 `wav`，并在 Qwen payload 中只传 `audio`、显式声明 `audio_only=true`，不再传 `video`；`evaluate.py` 新增 `--nisqa-python-bin`、`--nisqa-repo-dir`、`--nisqa-quality-model`、`--nisqa-tts-model` 等参数，把 NISQA 的可复现配置写进 `run_config`。
- 结果/产出：`A` 维度现在在代码层面已经具备 audio-only 通路；`python3 -m py_compile src/evaluate.py src/eval_lib/*.py src/eval_lib/experts/*.py` 通过；`python3 src/evaluate.py --no-run-expert --no-run-mllm --target A_Speech_Naturalness_Artifact ...` 的缺视频 smoke test 通过；另外用 `ffmpeg` 生成了一个 1 秒假视频，验证 `prepare_sample_media()` 会为 `A` 样本抽出 `16000 Hz wav`，且 `Qwen3-Omni` payload 只包含 `audio` 不包含 `video`；最后还验证了在未配置 NISQA repo/model 的情况下，`A_Speech_Naturalness_Artifact` 的 expert 错误会被记录为 per-sample error 而不会让整次评测崩掉，方便后续逐个接入真实模型。

## [2026-03-28]
- 用户要求：提醒以后每次做完都要更新 `.md`；同时想快速确认当前 benchmark 有哪些维度，以及每个维度主要在测什么。
- 我做的事情：先回看 `agents/metric_dimension.md`、`agents/规则.md` 和 `agents/WORK_LOG.md`，确认当前正式口径；随后把 `agents/规则.md` 里仍残留的旧规则同步掉，明确 `40` 是起始基线，但为补 coverage 可以直接扩到 `44/46`，不用再机械卡在整十。
- 结果/产出：当前 benchmark 仍按 `A / V / AV / AT / VT / AVT` 六个维度组织；文档规则已和最新工作方式对齐，后续 agent 不会再看到“默认 40 且不要扩”的旧说法。

## [2026-03-28]
- 用户要求：尽量把专家模型下载放进代码里自动完成，降低别人复现时的手工配置；先从 `NISQA` 做起，并实际跑一下确认下载链路是否可用。
- 我做的事情：给 `src/evaluate.py` 增加了 `--auto-download-experts`、`--expert-cache-dir`、`--nisqa-repo-ref` 等入口参数，把 NISQA 运行时配置扩展为“可显式给本地路径，也可自动拉取官方仓库快照”；在 `src/eval_lib/experts/nisqa.py` 里加入 GitHub ref 解析、zip 归档下载解压、缺失权重回退下载、缓存目录管理，以及更清楚的 `run_predict.py` 失败报错；同时把 `.cache/` 写入 `.gitignore`，并在 `agents/A_dimension_evaluation.md` 里补充了自动下载的复现说明。
- 结果/产出：`A_Speech_Naturalness_Artifact` 现在在默认情况下就能尝试自动准备 `NISQA` repo 和 `nisqa.tar/nisqa_tts.tar`，并且我用 `evaluate.py --target A_Speech_Naturalness_Artifact` 做了两轮 smoke test：第一轮在放开网络后成功把官方仓库快照和权重缓存到 `.cache/experts/nisqa/<commit_sha>/`，第二轮在离线状态下命中本地 cache 正常进入评测；当前剩余阻塞不是下载，而是本机 Python 环境还没装 `librosa`，所以 `run_predict.py` 会在真正出分前报 `ModuleNotFoundError`，这也已经被按样本记录进结果文件，便于后续继续补依赖。

## [2026-03-28]
- 用户要求：改用 `HAVABench` conda 环境来跑；写一份仓库级 `requirements.txt` 保证云上可复现；明确专家模型默认应落到固定本地目录而不是泛化的 cache 语义；同时把每次评测输出改成带时间戳的独立 run 文件夹。
- 我做的事情：确认本机存在 `HAVABench` conda 环境且 Python 版本为 `3.10.19`，同时发现该环境当前几乎没有任何评测依赖；结合官方 NISQA `env.yml` 和当前代码 import，新增仓库根目录 `requirements.txt`，把 `torch/torchaudio/torchmetrics/onnxruntime`、`librosa`、`numpy/scipy/pandas`、`matplotlib`、`scikit-learn`、`PyYAML`、`tqdm`、`requests` 等运行依赖固定下来；随后将 expert 资产默认目录从 `.cache/experts` 改为 `models/expert_assets`，并给 `evaluate.py` 增加 `--expert-asset-dir` 别名和 `--run-name`，让输出目录默认收口到 `outputs/<video_model>/<judge>/<targets>/<timestamp>/`。
- 结果/产出：仓库现在具备一份面向 `HAVABench` 环境的可安装依赖清单，专家模型默认会落到固定本地目录 `models/expert_assets`，并且每次评测输出都会自动生成独立的时间戳 run 文件夹，避免连续运行互相覆盖；下一步只需把 `requirements.txt` 安装进 `HAVABench` 环境并复跑样例，即可验证 `A_Speech_Naturalness_Artifact` 在该环境下的真实出分情况。

## [2026-03-28]
- 用户要求：确认专家模型权重是否改放到仓库内固定目录 `models/expert_model/`，并希望 `V_Identity_Consistency` 先按“本地固定权重 + 标准 InsightFace 部署”收口，而不是依赖运行时自动下载。
- 我做的事情：把全局专家默认目录从 `models/expert_assets` 改为 `models/expert_model`，同步更新 `src/eval_lib/common.py`、`src/evaluate.py`、`README.md`、`ENVIRONMENT.md`、`agents/A_dimension_evaluation.md` 和 `agents/V_Identity_Consistency_evaluation.md`；同时将 `V_Identity_Consistency` 的 `InsightFace` 运行逻辑改成先检查本地 `models/expert_model/insightface/models/<model_pack>/` 下是否已有 `.onnx` 权重，缺失时直接报清晰错误，不再偷偷触发模型下载；另外把这条 metric 的默认抽样帧数从 `32` 调整为 `24`，进一步向速度和稳定性折中靠拢。
- 结果/产出：当前仓库已经切到新的专家目录口径，`V_Identity_Consistency` 的推荐默认路径为 `models/expert_model/insightface/models/buffalo_l/`，后续只要用户手动把官方权重解压进去即可开始联调；由于根 `.gitignore` 仍然忽略整个 `models/`，这些大文件不会进入版本库。

## [2026-03-28]
- 用户要求：开始为 `V_Identity_Consistency` 部署视频侧专家模型，希望基于 `ArcFace / InsightFace` 选出合适方案，并按当前 `evaluate` 框架接入一个可复现的第一版 pipeline。
- 我做的事情：先核对 `V_Identity_Consistency` prompt，确认这个 metric 主要覆盖稳定近景、表情变化、视角变化和运动/遮挡下的身份一致性；随后决定第一版不单独维护 detector 与 ArcFace checkpoint，而是直接采用 `InsightFace FaceAnalysis + buffalo_l`，并在代码里新增 `src/eval_lib/experts/insightface_runtime.py` 与 `src/eval_lib/experts/v_identity_consistency.py`，实现自动下载模型包、按视频均匀抽帧、主脸跟踪、参考 embedding 构建和百分制聚合；同时把 expert 注册进 `src/eval_lib/expert_registry.py`，给 `src/evaluate.py` 增加 `InsightFace` 相关 CLI/runtime 配置，并将 `requirements.txt` 扩展为包含 `insightface`、`opencv-python-headless` 和 `onnxruntime-gpu`。最后补写 `agents/V_Identity_Consistency_evaluation.md`，明确模型选择、缓存位置、评分信号和 license 注意事项。
- 结果/产出：当前仓库已经具备 `V_Identity_Consistency` 的第一版专家评测骨架，后续只需要在云上按现有 `requirements.txt + torch 2.8.0 cu128` 口径安装依赖，就能直接开始联调真实视频；当前分数映射仍是首版工程阈值，等拿到第一批生成视频后再统一校准一次并冻结即可。

## [2026-03-28]
- 用户要求：不要再走 `conda install` 这条路，评测依赖统一用 `pip` 直接安装，并希望 `torch` 等库也纳入一套更现代的 pip 版本方案。
- 我做的事情：将仓库根目录的依赖方案改成 `pip-only`：重写 `requirements.txt` 为基础运行依赖，去掉直接内嵌的 `torch` 栈；新增 `requirements-torch-cpu.txt`、`requirements-torch-cu121.txt`、`requirements-torch-cu118.txt` 三个 PyTorch 官方源变体文件，统一到 `torch/torchaudio/torchvision 2.4.1/2.4.1/0.19.1`；同时新增 `ENVIRONMENT.md`，把 Python 版本、pip 安装顺序、专家资产目录和 outputs 时间戳目录结构都写清楚，并在 `agents/A_dimension_evaluation.md` 补充“runtime libraries 只走 pip，不走 conda install”的口径。
- 结果/产出：当前仓库的正式环境配置已经切成“`pip install -r requirements.txt` + 选择一个 torch variant 文件”的结构，更适合直接搬到云上复现，也避免了 CPU/GPU 机器在单一 requirements 文件里互相冲突。

## [2026-03-28]
- 用户要求：先不要继续在本地装依赖，而是把文件整理好，后续到云上再按文档安装；要求仓库里至少有一份清晰的 `requirements.txt` 和一个可直接照抄的安装说明。
- 我做的事情：确认本地已无残留安装进程后，停止所有继续装包的动作；将根目录 `README.md` 重写为环境安装入口，明确 `pip-only`、GPU 机器优先使用 `requirements-torch-cu121.txt` 或 `requirements-torch-cu118.txt`、专家资产目录和 outputs 目录规则；同时补强 `ENVIRONMENT.md`，加入云上推荐安装顺序和 `cu121/cu118` 切换说明。
- 结果/产出：当前用户后续只需要在云上执行 `python -m pip install -r requirements.txt`，再根据机器选择一个 `requirements-torch-*.txt`，即可按仓库文档完成环境准备；本地不再继续进行依赖安装，避免污染开发机状态。

## [2026-03-28]
- 用户要求：嫌之前拆出来的 `requirements-torch-*.txt` 太多；明确自己只考虑 GPU 机器，要求默认改成 CUDA `12+`，并把 torch 栈升级到 `2.8`。
- 我做的事情：基于 PyTorch 官方 previous versions 页面，将仓库依赖方案进一步收口为“单个 `requirements.txt` + README/ENVIRONMENT 中直接写 GPU torch 命令”；删除 `requirements-torch-cpu.txt`、`requirements-torch-cu118.txt`、`requirements-torch-cu121.txt` 三个附加文件；把默认 GPU 口径改成 `torch==2.8.0`、`torchvision==0.23.0`、`torchaudio==2.8.0`，并使用官方 CUDA `12.8` wheel index，再单独安装 `torchmetrics==1.7.3`；同步更新 `README.md`、`ENVIRONMENT.md` 和 `agents/A_dimension_evaluation.md` 的安装说明。
- 结果/产出：现在仓库层面的环境入口只剩下一份 `requirements.txt`，其余 GPU 专属安装动作都直接写在文档里，更适合用户在云上照抄执行；默认 torch 栈已经切到较新的 `2.8.0 + cu128` 口径。

## [2026-03-28]
- 用户要求：开始搭视频生成侧；把 `videogen/` 作为入口，准备接本地 clone 的 `LTX2.3`，并提供一个根据 prompt JSON 批量生成视频的脚本；无需在当前机器上下载环境或模型，但要说明 clone 到仓库里时的注意事项和上游需要改什么。
- 我做的事情：检查到仓库里已经有空的 `videogen/` 目录后，先把 `.gitignore` 从“整目录忽略”改成“只忽略 `videogen/vendor/`、`videogen/manifests/`、`videogen/runs/` 等本地产物”；随后新增 `videogen/README.md`、`videogen/run_ltx23_batch.py`、`videogen/ltx23_adapter.py`，并把 `videogen/videogen.py` 改成入口包装。`run_ltx23_batch.py` 直接复用 `src/eval_lib/discovery.py` 的 selector 逻辑，支持 `--target / -A / -AT / -all`，默认把输出落到 `data/videos/<model_name>/<metric>_<id>.mp4`，并先写 `manifest.jsonl`；`ltx23_adapter.py` 约定了 benchmark 侧期望的 LTX 单条生成 CLI 形状，只要求上游能接受 `--prompt`、`--output`、`--seed`、`--width/height`、`--num-frames`、`--fps`、`--guidance-scale`、`--num-inference-steps` 这组参数即可。
- 结果/产出：视频生成侧现在已经有一套可跟踪的仓库内入口，且上游 vendor repo 会被隔离在 `videogen/vendor/` 下不进 Git；`python3 -m py_compile videogen/*.py` 通过，`python3 videogen/run_ltx23_batch.py --target A_Speech_Naturalness_Artifact --model-name ltx23 --limit 2` 的 manifest-only dry-run 通过，并成功产出 `videogen/manifests/ltx23/A_Speech_Naturalness_Artifact.jsonl`，输出命名与 `src/evaluate.py` 已对齐。

## [2026-03-28]
- 用户要求：不要把 videogen 做得太复杂；当前目标只是复现别人的模型，不需要先做统一接口；`videogen/` 下面应该直接有一个模型目录 `LTX2.3`。
- 我做的事情：保留了前一轮已经搭好的通用脚手架，但把当前实际入口进一步收口到 `videogen/LTX2.3/`；新增 `videogen/LTX2.3/README.md` 和 `videogen/LTX2.3/generate_from_json.py`，让用户可以直接在这个模型目录里工作，不必先关心 `videogen/` 根目录的通用层。这个模型专属脚本默认把上游 clone 位置设为 `videogen/LTX2.3/repo/`，把 manifest 输出到 `videogen/LTX2.3/manifests/`，并在 `--run` 时默认寻找 `videogen/LTX2.3/repo/infer_hava.py` 作为单 prompt 入口；同时把 `.gitignore` 补充为忽略 `videogen/LTX2.3/repo/`、`manifests/`、`runs/`，并更新 `videogen/README.md`、`agents/工作内容.md` 说明当前活跃模型目录就是 `LTX2.3`。
- 结果/产出：现在用户如果只想复现 `LTX2.3`，直接用 `python videogen/LTX2.3/generate_from_json.py --target <metric>` 就能先产出任务清单；`python3 -m py_compile videogen/LTX2.3/generate_from_json.py` 通过，`python3 videogen/LTX2.3/generate_from_json.py --target AVT_High_Constraint --limit 1` 的 dry-run 也通过，并正确写出 `videogen/LTX2.3/manifests/ltx23/AVT_High_Constraint.jsonl`。

## [2026-03-28]
- 用户要求：确认我是否已经真正读过 `LTX2.3` 代码，当前脚本是不是已经能直接跑；如果要为了 8 卡批量加速，是否值得把真实模型代码 clone / 接进来继续改。
- 我做的事情：明确区分了“benchmark 侧包装脚本”和“真实 LTX2.3 上游代码”两件事；同时在本机用 `find /home/chatgpt9 -maxdepth 4` 检索了名称里带 `ltx/LTX` 的目录和文件，确认当前这台机器的可见路径下没有现成的 `LTX2.3` 代码仓库可直接读取。
- 结果/产出：当前我还没有读到真实的 `LTX2.3` 推理代码，所以 `videogen/LTX2.3/generate_from_json.py` 现在只是“批量任务入口 + 命名对齐 + manifest 生成器”，不是已经和真实上游 CLI 严丝合缝接好的最终版；如果用户提供服务器上实际部署的 `LTX2.3` 代码路径，下一步应直接基于那个真实入口改批量脚本和 8 卡分片，而不是盲目再 clone 一份。

## [2026-03-28]
- 用户要求：既然需要研究真实代码，那就直接把官方 `LTX2.3` clone 到 `videogen/` 下面并研究它，再判断怎么批量跑更快。
- 我做的事情：使用 `git clone --depth 1 https://github.com/Lightricks/LTX-Video.git videogen/LTX2.3/repo` 拉取了官方仓库；随后直接检查了 `README.md`、`repo/inference.py` 和 `repo/ltx_video/inference.py`，确认官方真实入口是 `repo/inference.py`，底层由 `InferenceConfig` + `infer()` 驱动；同时确认官方 CLI 的 `--output_path` 只是输出目录，真正文件名会在代码里按 prompt/seed/resolution 自动生成，不适合 benchmark 直接拿来做 `<metric>_<id>.mp4` 命名。基于这个结论，我新增了 `videogen/LTX2.3/infer_one.py`，用临时目录调用官方 `repo/inference.py`，再把生成出来的 mp4 重命名到 benchmark 目标路径；并把 `videogen/LTX2.3/generate_from_json.py` 的默认 `--entry-script` 从占位的 `repo/infer_hava.py` 改为这个 wrapper。
- 结果/产出：现在我已经真正读过并接上了官方 LTX 代码，不再是空 wrapper 状态；`python3 -m py_compile videogen/LTX2.3/infer_one.py videogen/LTX2.3/generate_from_json.py` 通过，`python3 videogen/LTX2.3/infer_one.py --help` 正常；目前可以确定的 8 卡策略也更清楚了：最稳的是 8 个独立进程分别设置 `CUDA_VISIBLE_DEVICES`，都调用同一个 `generate_from_json.py --run`，而不是先去改官方单进程推理做复杂分布式。

## [2026-03-28]
- 用户要求：明确“现在到底该用什么命令”，并确认在给定 prompt 地址和输出目录地址时，输出视频是否已经会被改成 benchmark 需要的固定命名。
- 我做的事情：回看 `videogen/LTX2.3/generate_from_json.py`、`videogen/run_ltx23_batch.py` 和 `videogen/LTX2.3/infer_one.py` 的参数约定，确认当前命令入口支持 `--prompt-root`、`--target`、`--video-dir`、`--run`，且真实写文件时已经通过 `infer_one.py` 把官方随机文件名重命名为 `<metric>_<id>.mp4`。
- 结果/产出：当前正确用法是把“prompt 地址”理解为 `data/prompts` 根目录配合 `--target <metric>`，而不是直接给单个 json 文件路径；“输出文件夹地址”可以直接通过 `--video-dir` 指定；如果走 `generate_from_json.py --run`，最终写出的文件名已经会固定成例如 `A_Speech_Naturalness_Artifact_1.mp4`、`AT_Content_Richness_7.mp4` 这类 benchmark 命名，而不是官方 `inference.py` 自带的随机长文件名。

## [2026-03-28]
- 用户要求：明确表示自己一直都要 8 卡并行跑，不希望 8 卡只是“可选建议”。
- 我做的事情：将 `videogen/run_ltx23_batch.py` 改为正式支持 `--num-shards`、`--shard-index`、`--worker-label`；分片逻辑按稳定排序后的 job 列表取模切分，manifest 文件名会自动带上 `shardXXofYY`，避免多个 worker 相互覆盖。同时新增 `videogen/LTX2.3/launch_8gpu.py`，默认绑定 `0,1,2,3,4,5,6,7` 这 8 张卡，自动起 8 个独立进程、分 8 份任务、写独立日志到 `videogen/LTX2.3/runs/<timestamp>__<label>/gpu*.log`。最后更新了 `videogen/LTX2.3/README.md` 和 `agents/工作内容.md`，把 8 卡并行命令写成正式推荐用法。
- 结果/产出：当前 LTX2.3 生成侧的默认策略已经是 8 卡分片并行，而不是单卡；`python3 -m py_compile videogen/run_ltx23_batch.py videogen/LTX2.3/launch_8gpu.py` 通过，`python3 videogen/LTX2.3/generate_from_json.py --target AT_Content_Richness --num-shards 8 --shard-index 3 --limit 16` 的 dry-run 通过，并正确产出 `AT_Content_Richness__shard03of08.jsonl`，只包含当前 shard 的样本。

## [2026-03-28]
- 用户要求：把当前本地修改提交并推送到远端仓库，同时保持 `.vscode/settings.json` 不进入版本库。
- 我做的事情：检查当前 `master` 分支的工作区和暂存区状态，确认本轮需要提交的评测框架、prompt 扩充、环境文档和 `videogen/LTX2.3` 相关改动都已加入索引；随后补记这条日志，准备以不包含 `.vscode/settings.json` 的范围创建提交并推送到 `origin/master`。
- 结果/产出：本轮提交范围已经明确，仓库内文档也同步记录了这次推送动作；下一步只需完成 `git commit` 和 `git push` 即可把当前本地状态同步到 GitHub。

## [2026-03-28]
- 用户要求：排查云端运行 `videogen/LTX2.3/generate_from_json.py` 时出现的 `ValueError: No prompt files were discovered under the prompt root.`，并确认 `smoke16` 的含义以及云端路径下应该怎么运行。
- 我做的事情：检查了 `videogen/LTX2.3/generate_from_json.py`、`videogen/run_ltx23_batch.py` 和 `src/eval_lib/discovery.py`，定位到问题不是 prompt 文件不存在，而是 `generate_from_json.py` 之前只注入了 `--manifest-root` 和 `--ltx-root`，没有把 `--prompt-root`、`--video-root` 绑定到仓库绝对路径，导致一旦不在仓库根目录执行，或者通过 `launch_8gpu.py` 这种把 `cwd` 切到 `videogen/LTX2.3` 的入口运行，就会错误地去相对目录下找 `data/prompts`；随后我把默认 `prompt-root` 和 `video-root` 都改成基于仓库根目录的绝对路径。
- 结果/产出：`generate_from_json.py` 现在即使从 `/tmp` 这类非仓库目录启动，也能正确发现 `data/prompts` 并产出 manifest；验证命令 `python3 /home/chatgpt9/repos/Benchmark/HAVABench/videogen/LTX2.3/generate_from_json.py --target AT_Content_Richness --limit 1` 已通过，首个输出路径为 `.../data/videos/ltx23/AT_Content_Richness_1.mp4`，说明默认路径推断已恢复正常。

## [2026-03-28]
- 用户要求：把这次修复更新到代码里，并让 `videogen/LTX2.3` 的 8 卡入口在 worker 失败时把报错直接打到终端，随后推送到远端，方便云端重新 `pull`。
- 我做的事情：补强了 `videogen/LTX2.3/launch_8gpu.py`，新增失败日志尾部打印逻辑：当任一 GPU worker 非零退出时，launcher 会把对应 `gpu*.log` 的末尾若干行直接输出到 stderr，同时附上失败命令和日志路径；并把这个行为写入 `videogen/LTX2.3/README.md`，避免后续还要手动去 `runs/...` 目录排查。
- 结果/产出：现在 `launch_8gpu.py` 不再只给出 `code=1` 这种低信息量状态，而是会把失败 worker 的关键 traceback 直接带到终端；结合前一条的默认路径修复，云端再 `pull` 之后就可以一边用 8 卡跑，一边直接在主终端看失败原因。

## [2026-03-28]
- 用户要求：把仓库中的 `.vscode/settings.json` 加入 `.gitignore`，避免这个本地 IDE 配置继续参与版本控制。
- 我做的事情：检查了 `.gitignore` 和 Git 索引，确认虽然原先已经忽略了整个 `.vscode/` 目录，但 `settings.json` 由于历史上已被跟踪，仍会持续出现在 `git status`；随后我将忽略规则收紧为精确的 `.vscode/settings.json`，并准备把这个文件从 Git 索引中移除而不删除本地文件。
- 结果/产出：后续 `.vscode/settings.json` 将作为纯本地文件存在，不再干扰仓库状态或进入提交。

## [2026-03-28]
- 用户要求：质疑 `videogen/LTX2.3` 生成脚本为什么默认假设仓库里就有 `repo/`，并询问是否可以把本地 clone 的 LTX 上游代码也一起推到 GitHub。
- 我做的事情：回看了 `generate_from_json.py` 和 `ltx23_adapter.py`，确认当前默认注入 `--ltx-root videogen/LTX2.3/repo` 的假设过强，这是我此前为了本地读官方代码方便留下来的本地默认值，不适合作为跨机器复现前提；随后把逻辑改成“只有本地确实存在 `videogen/LTX2.3/repo/` 时才自动使用，否则依赖显式 `--ltx-root` 或环境变量 `LTX23_ROOT`”，并让 `--ltx-root` 自动透传给 `infer_one.py`，不再要求用户额外手写 `--repo-root`。同时更新了 `videogen/LTX2.3/README.md` 的命令示例。
- 结果/产出：现在 LTX 源码路径不再被硬编码假设，云端如果 LTX 代码放在任意其他位置，只需要传一次 `--ltx-root /abs/path/to/LTX-Video` 即可；至于把本地 clone 的上游 repo 直接推到 benchmark 仓库，这仍不是默认推荐方案，因为会把第三方上游源码和 benchmark 自身历史绑在一起，增加仓库体积和同步成本。

## [2026-03-28]
- 用户要求：明确要求当前 benchmark 仓库本身就应该 push 上去，服务器只要 `pull` 下来就能用，不接受再额外假设某个机器上“刚好已经有 `videogen/LTX2.3/repo`”。
- 我做的事情：检查了本地 `videogen/LTX2.3/repo`，发现总大小约 `710M`，但其中 `356M` 是上游 `.git` 历史，另外约 `354M` 是 `docs/_static` 演示 gif；真正推理所需源码和配置不到 `1MB`。因此我把 `repo/` 转成随仓库提交的源码快照：将上游 `.git` 备份移到 `/tmp/ltx23_repo_git_backup_20260328`，将 `docs/_static` 备份移到 `/tmp/ltx23_repo_docs_static_backup_20260328`，并在根 `.gitignore` 中改为只忽略 `videogen/LTX2.3/repo/docs/_static/`，不再忽略整个 `repo/`。同时把 `videogen/LTX2.3/README.md` 改成“仓库已自带可运行的 `repo/` 快照”的口径。
- 结果/产出：后续这个 benchmark 仓库 push 上去后，服务器只要 `git pull` 就会拿到 LTX 所需的源码目录，不再依赖机器上额外单独 clone 上游仓库；同时又避免把上游完整历史和几百 MB 的演示素材塞进主仓库历史。

## [2026-03-28]
- 用户要求：说明自己服务器上真正跑通的并不是 `repo/inference.py`，而是官方给的 `python -m ltx_pipelines.ti2vid_two_stages ...` 命令，希望 benchmark 批量脚本能对接这条入口。
- 我做的事情：给 `videogen/run_ltx23_batch.py` 新增了 module 模式参数：`--pipeline-module`、`--checkpoint-path`、`--distilled-lora-path`、`--distilled-lora-scale`、`--spatial-upsampler-path`、`--gemma-root`；同时在 `videogen/ltx23_adapter.py` 里加入 `build_pipeline_module_command()`，让 batch launcher 可以直接组装 `python -m ltx_pipelines.ti2vid_two_stages --prompt ... --output-path ...` 这类官方命令，而不再强制走 vendored `repo/inference.py`。最后同步更新了 `videogen/LTX2.3/README.md` 的示例。
- 结果/产出：现在 LTX2.3 批量生成侧已经支持两种上游模式：`repo/inference.py` 和你服务器上已跑通的 `ltx_pipelines.ti2vid_two_stages`；后者更适合你当前云端环境，因为它直接复用你已经配置好的权重和 Python 依赖。

## [2026-03-30]
- 用户要求：把当前仓库里所有和 `videogen` 相关的内容清掉，因为视频生成后续由另一个独立仓库负责。
- 我做的事情：基于现有工作区状态，保留用户在评测实现侧的其他改动不动，只清理 `videogen` 这条线：确认 `videogen/` 目录及其下所有已跟踪文件都已进入删除状态；同时从 `.gitignore` 里移除 `videogen` 相关忽略规则，并把 `agents/工作内容.md` 里仍把 `videogen` 视作当前工作面的描述删掉。
- 结果/产出：这个仓库会恢复成“只负责 benchmark prompt / evaluation”的范围，视频生成侧不再作为本仓库的组成部分；`WORK_LOG.md` 保留旧记录用于追溯，但最新状态已经明确 `videogen` 已迁出到外部仓库维护。

## [2026-03-30]
- 用户要求：将当前本地改动统一提交并推送到远端。
- 我做的事情：在保留用户现有评测侧修改的前提下，准备把这轮工作区中的两部分内容一起提交：一是 `videogen/` 及其文档引用的清理，二是 `V_Identity_Consistency` 相关的专家实现、说明文档和 `evaluate.py` 侧接线更新。
- 结果/产出：本轮提交会把仓库重新收口到 benchmark prompt / evaluation 主线，并把当前可见的本地评测实现改动一起同步到 `origin/master`。
