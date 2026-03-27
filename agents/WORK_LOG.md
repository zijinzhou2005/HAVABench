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
