# aox · Agent Orchestration Matrix（v1.0.0）

[![CI](https://github.com/larkinlai666-cmd/aox/actions/workflows/ci.yml/badge.svg)](https://github.com/larkinlai666-cmd/aox/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**信任前沿主控模型的极简多 Agent 编排协议与薄内核。**
*(A thin, honest, zero-dependency multi-agent orchestration kernel that trusts frontier coordinators instead of micromanaging them with rigid rules.)*

## 核心理念（v1.0 架构重构）

1. **信任主控，激活主观能动性**：前沿主控模型拥有完整的任务上下文与推理力。`aox` 彻底移除静态关键词分类、魔法打分权重、固定 12 角色模板与硬编码模型版本目录——[SKILL.md](SKILL.md) 压缩至 **< 4.5KB**（内置 `self-check` 防膨胀门禁），只通过 4 个核心思考问题引导主控自主决定「要不要拆、派给谁、开几个、何时切走与切回」。
2. **只留 4 个确定性原语 + 宿主原生优先**：
   - **`observe`**：诚实汇报实时阵容、工具能力、本机 7 天半衰期衰减战绩、三态熔断健康度与外接实时配额传感器数据（绝不把“在线”伪装成“有额度”）。
   - **`submit`**：统一任务契约执行器（CLI / ACP / 本地 HTTP），绝不私自偷换目标；硬守政策红线、`.aox/` 与 `.git/` 不可写边界、独占写域（同快照根可写串行独立审计，并行写请使用独立 git worktree）、运行时预算（`maxAgents` / `maxSeconds`）、取槽位后二次健康校验与 `half_open` 单路金丝雀租约。
   - **`report`**：对称记录成功与失败事件（`events.jsonl`，支持 `--event-id` 幂等防重与 `--driver` 隔离实例）；T3/原生宿主派发后手动调用，`submit` 已自动记账勿重复上报；任意一次成功立即清除对应冷却与退避计数，彻底消灭“只记失败不记成功”导致的永久降级死环。
   - **`cancel`**：在宿主中止子任务后，核查中断写路径的磁盘恢复状态（任务运行中止由宿主负责）。
   - 检测到宿主具备原生编排能力（T3 Code `delegate_task`、Antigravity 原生子代理/`run_workflow`，以及用户显式触发 `/swarm` 时的 Swarm）时，优先用宿主原生能力，绝不重复造轮子。
3. **三态半开熔断 + 可插拔实时配额传感器（彻底终结 4 小时盲锁）**：
   - 精确解析相对时长（`in 15 min`）与绝对重置时间点（`Try again at 2:15 PM` / `14:30后恢复`）；无明确重置时间时采用 `15m → 30m → 60m → 120m` 指数退避，普通超时仅模型级 3 分钟退避，绝不误封整账号。
   - 到达软静默期自动进入 `half_open`（单路金丝雀试探），一通即刻满血回池；并支持通过 `config sensor set` 或 `AOX_QUOTA_SENSOR_FILE` 挂接任意外部只读配额 JSON 快照（如 `AITFBOYS Keeper` 的 `usage-limits` 输出），零私有爬虫、零凭据落盘。
4. **内核与外围维护工具物理分离**：
   - `engine/` 专注极薄确定性内核（观测、契约执行、三态熔断、写域护栏、本地零 Token 推理）；
   - `tools/` 承载完全可选的外围工具（跨桌面 `sync` / `doctor`、五道护栏安全 `updater`、零 Key 外部榜参考 `benchmarks`），关闭它们不影响内核一行代码。

## 快速安装

```bash
git clone https://github.com/larkinlai666-cmd/aox.git
```

### macOS / Linux
```bash
bash <aox_dir>/bin/install.sh
# 可选：叠加个人红线预设或开启稳定版自动追新
bash <aox_dir>/bin/install.sh --preset agy-codex-opus --auto-update stable
```

### Windows (PowerShell)
```powershell
powershell -ExecutionPolicy Bypass -File <aox_dir>/bin/install.ps1
powershell -ExecutionPolicy Bypass -File <aox_dir>/bin/install.ps1 -Preset agy-codex-opus -AutoUpdate stable
```

## 常用命令

```bash
# 1. 实时观测阵容、三态健康度、外接配额传感器与 7 天衰减战绩
python -B -X utf8 engine/cli.py observe
python -B -X utf8 engine/cli.py observe --caps <caps.json> --host <channel/model> --folder .

# 2. 对称记录成功或失败（T3/原生派发后调用，可附 --event-id 防重 / --driver 隔离实例；submit 已自动记账勿重报）
python -B -X utf8 engine/cli.py report --target codex/<model> --outcome success --task-tag review --quality 5 --event-id run-1
python -B -X utf8 engine/cli.py report --target codex/<model> --outcome quota --error-text "Try again at 2:15 PM"

# 3. 实况探活与熔断管理
python -B -X utf8 engine/cli.py probe                    # 刷新外接只读传感器并自动对账
python -B -X utf8 engine/cli.py probe codex --active     # 可选：对冷却中通道跑轻量只读探活
python -B -X utf8 engine/cli.py health list
python -B -X utf8 engine/cli.py health lease codex/<model> --owner run-1 --ttl 600
python -B -X utf8 engine/cli.py health release codex/<model> --owner run-1
python -B -X utf8 engine/cli.py health recover codex/*

# 4. 统一任务契约执行（支持单路与带预算上限的并发批量）
python -B -X utf8 engine/cli.py submit investigate . "核查核心逻辑" --cli codex --model <model>
python -B -X utf8 engine/cli.py submit --plan - --max-agents 4 --max-seconds 300 <<'JSON'
{"jobs":[{"mode":"investigate","folder":".","target":{"cli":"codex","model":"<model>"},"prompt":"分片A"}]}
JSON

# 5. 本机持久配置（永久无额度、多模型 ACP 壳子、外接实时配额传感器、自动追新）
python -B -X utf8 engine/cli.py config quota set grok/* no_quota --reason "未订阅"
python -B -X utf8 engine/cli.py config agent add opencode <provider>/<model> --note "OpenCode ACP 托管"
python -B -X utf8 engine/cli.py config sensor set keeper --file <path/to/quota_snapshot.json> --ttl 600
python -B -X utf8 engine/cli.py config auto-update stable
python -B -X utf8 engine/cli.py config show

# 6. 独立外围工具（同步、体检、安全更新、可选外部榜冷启动参考）
python -B -X utf8 engine/cli.py sync --apply
python -B -X utf8 engine/cli.py doctor --json
python -B -X utf8 engine/cli.py update --check
python -B -X utf8 engine/cli.py update
python -B -X utf8 engine/cli.py bench refresh
```

## 外接实时配额传感器标准格式（可选）

任何只读本地 JSON 文件均可作为 AOX 实时配额源（零网络、零脚本注入）：

```json
{
  "observedAt": 1797750000,
  "channels": {
    "codex": { "remainingPct": 68, "resetsAt": 1797768000 },
    "antigravity": {
      "families": {
        "gemini": { "remainingPct": 90, "resetsAt": 1797764000 },
        "claude": { "remainingPct": 72, "resetsAt": 1797764000 }
      }
    }
  }
}
```

## 本地验证

```bash
python -B -X utf8 engine/cli.py self-check
python -B -X utf8 -m unittest discover -s tests -p "test_*.py" -v
```

## License

Released under the [MIT License](LICENSE).
