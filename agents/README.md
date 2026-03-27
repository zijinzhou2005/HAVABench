# Agents

`agents/` 是本地 agent 工作总入口，统一收纳 benchmark 相关的规则、交接、脚本和台账。

## 1. 目录职责

- `README.md`：总入口和阅读顺序
- `规则.md`：硬规则、工作流和输出约束
- `工作内容.md`：当前状态、已完成内容、下一步重点
- `WORK_LOG.md`：按时间记录的详细工作日志和决策原因
- `metric_dimension.md`：metric 规划、范围和覆盖说明
- `code/`：可复用脚本
- `ledgers/`：按 metric 维护的覆盖台账
- `templates/`：ledger 和文档模板

## 2. 阅读顺序

1. 先看 `规则.md`
2. 再看 `工作内容.md`
3. 再看 `WORK_LOG.md`
4. 再看 `metric_dimension.md`
5. 需要执行脚本时看 `code/README.md`
6. 需要核对覆盖情况时看 `ledgers/`

## 3. 维护规则

- 所有 agent 相关内容统一放在 `agents/` 下，不再新增额外的 agent 工作区目录。
- 新脚本放进 `agents/code/`，新台账放进 `agents/ledgers/`，新模板放进 `agents/templates/`。
- 与用户协作直接相关的硬规则写进 `规则.md`，不要只散落在聊天记录里。
- 能帮助下一位 agent 快速接手的信息，优先补到 `工作内容.md`。
- 详细过程、决策原因、用户额外要求和问题追溯统一补到 `WORK_LOG.md`。
