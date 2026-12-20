---
name: aox
metadata:
  version: "1.0.0"
description: >-
  aox v1.0 · 信任前沿主控的 Agent 军团排兵布阵协议与极薄内核。围绕「让最适合的 Agent 干最擅长的事」
  呈现能力画像、专长禁忌与三态实时健康度，引擎只守硬边界与对称自愈。
---

# aox · Agent 军团排兵布阵与极简编排协议（v1.0）

**核心使命：让最适合的 Agent 干最擅长的事——把最难的核心任务交给对应维度最强、工具链最契合的强核，把独门情报留给专精通道，把弱模型/本地模型隔离在复杂工作之外。**
**调度原则：你是当前工作区智力最高的主控。先独立思考再排兵布阵，绝不让脚本替你做死板判断。**

## 一、排兵布阵 4 个判断（主控自主决策）

1. **值不值得展开？（默认单兵直出）**
   自己直出更快更准或须上下文连贯时**不拆**；仅在物理独立切片可并行、需隔离调研噪音、或重大架构/交付需异源防盲区时展开。
2. **谁最适合、开几个？（按 `missionView` 精准点将）**
   委派前先跑 `observe`，直读 `missionView`（三源权威榜智力/四维倾向、`(CLI+Model)` 实操分、专长 `specialties` 与禁忌 `avoidFor`、本机衰减战绩、实时配额）：
   - **重工程与硬伤审查**：锁定工程与终端工具链最强的 `S/A` 强核；**禁将重工程降级派给 `avoidFor: heavy-coding` 专精通道或弱模型**。
   - **全网深研 vs 独门情报**：深研派给原生联网深读强核（非审查同厂牌合适就多开）；海外 X/社媒与红队点海外专精通道；中文社区点中文专精通道。
   - **架构督导与终审**：优先达标**异源大脑家族**强核；无第二达标异源核时宁同脑干净上下文复核，不拉弱模型充数。
   - **批量初筛/降噪**：有本地零 Token 或轻快模型时顺手卸载，不拿旗舰烧杂活。
   - **宿主原生优先**：T3 用 `delegate_task`（显式 `target.model`、省 `runtimeMode`、禁轮询）；AGY 用原生子代理/`run_workflow`（仅用户显式触发 `/swarm` 时用 Swarm）；终端用 `aox submit`。
3. **故障或停滞，何时切走？（分清原因、保现场）**
   普通卡顿/超时仅短退避该模型并核现场；额尽按配额域退避并对同批同通道兄弟 `task_cancel` 止损，热切存活 `S/A` 强核（禁跨梯队降级）。支持热换脑的会话保上下文换模型，否则带交接包续作。
4. **何时切回来？（禁凭记忆永久拉黑）**
   新轮次重跑 `observe`：传感器有余量或静默期满进 `half_open` 时，原生宿主先 `health lease` 占单飞位再放 1 路试探——成功即 `report --outcome success` 回池，非额尽失败用 `health release` 释放。

## 二、4 张原语卡与 4 条硬底线

- 原语卡：[advise](modes/advise.md)（判断·只读）、[investigate](modes/investigate.md)（证据·只读）、[build](modes/build.md)（变更·独占写）、[review](modes/review.md)（裁决·只读带 diff）。
- 硬底线：① 防递归（`AOX_ACTIVE=1`）、守 `policy.json` 红线与 `.aox/` 只读边界，重大架构变更先拍板；② 同根可写串行独立审计（并行写用独立 worktree + 半页契约与零重叠 `writePaths`），中断写用 `cancel` 核现场，共享台账主控单点刷新；③ 原生派发后用 `report`（附 `--event-id`/`--driver`）**对称记成败**（`submit` 自动记账勿重报）；④ 实质多 Agent 交付末附 1 行 `[aox]` 摘要。

## 三、引擎入口

```bash
python -B -X utf8 <skill_dir>/engine/cli.py observe [--caps <caps.json>] [--host <ch/model>] [--folder .]
python -B -X utf8 <skill_dir>/engine/cli.py report --target <ch/model> --outcome <success|quota|timeout|stalled|error> [--driver <drv>] [--event-id <id>] [--error-text "..."]
python -B -X utf8 <skill_dir>/engine/cli.py health <list|lease|release|recover> [<ch/model>] [--owner <id>]
python -B -X utf8 <skill_dir>/engine/cli.py probe [channel] [--active]
python -B -X utf8 <skill_dir>/engine/cli.py submit <mode> <folder> "<prompt>" --cli <cli> --model <model>
python -B -X utf8 <skill_dir>/engine/cli.py submit --plan - --max-agents 4 --max-seconds 300
```
