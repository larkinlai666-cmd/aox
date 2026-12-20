# aox · Agent Orchestration Matrix（v0.7.0）

[![CI](https://github.com/larkinlai666-cmd/aox/actions/workflows/ci.yml/badge.svg)](https://github.com/larkinlai666-cmd/aox/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**开源通用、跨设备自适应、基于外部权威评测源（智力 + 4 项能力倾向）与复杂度门禁的多模型弹性编排 Skill 与零依赖轻量引擎。**
*(Open-source, zero-dependency, fleet-adaptive multi-agent orchestration skill & CLI/ACP/local-HTTP engine powered by external benchmarks and strict complexity gates.)*

`aox` 面向任意项目类型（软件研发、游戏设计与数值仿真、深度调研、写作汇报、知识工程）和任意设备算力格局：
- **外部权威评测源（含模型 + CLI 壳子实操与联网工具链边界）+ 极简收敛打分 + 复杂度硬门禁**：拒绝低效自评测，也拒绝维护繁杂的吞吐/性价比参数；只从三个零 Key 官方一手权威源（**Epoch AI ECI** 纯模型客观智力底盘 + **LMArena 官方多赛道含 Search Arena** + **Terminal-Bench 4.1.0「CLI Agent + 模型」组合实战**）按需拉取并缓存本机，收敛成**「1 个智力分 + 4 项能力倾向（`reasoning` / `coding` / `writing` / `search`）」**，其中工程 `coding` 优先匹配真实 `(CLI + Model)` 组合分，全网调研 `search` 同时结合壳子原生搜索/网页深读工具链与第一方通道亲和，自动锚定当前前沿天花板定级（`S / A / B / C`）与复杂度准入（`high / medium / low`），让当前最优秀的模型与壳子承担最重要且最适合的工作，**能力一般的模型严格隔离在复杂工作之外**；
- **按真实接入阵容求最优解，区分大脑家族与壳子通道，支持按配额域分级熔断与热故障转移**：自动盘点当前用户真实接入且有额度的 Agent 与高能力大脑家族数，动态生成最贴合的协作拓扑；明确**同壳异脑 ≠ 同脑**（多模型托管壳子内不同大脑家族之间即为真异源）；并发总路数由物理独立子任务切片数决定（可按需突破 4 路，默认只读 10 路 / 写 6 路），**非审查类任务显式允许同厂牌同模型并发多开**；运行中任一主力通道触发额度耗尽或超时，按通道 `quotaScope`（共享订阅账号触发 `channel/*` 全通道熔断，多模型独立配额壳子触发 `channel/family:<family>` 家族级熔断）自动切换至存活满血 `S / A` 强核，绝不连环撞死同账号兄弟模型或跨梯队降级至弱通道；
- **强 Agent 化约束 + 四大成熟桌面端一等公民**：云端调度成员统一通过成熟 Agent 壳子（原生 CLI 或标准 ACP，如 `OpenCode` / `DeepSeek Harness`）入列，`aox` 零云端密钥；除 T3 Code 外，开箱适配 **Codex / Antigravity / Claude Code / OpenCode** 四大成熟桌面端（自动分发技能目录、GUI 精简 `PATH` 兜底、宿主环境变量自动识别主控与 `run --plan -` 管道并发）；
- **本机无额度配置 + 多模型壳子登记 + 能力校准 + 可替代生态位**：独立持久化本机 `local_config.json` 与 `benchmark_cache.json`（均不进 Git、不进云盘、升级与切换预设不丢失），精准记录哪些接口 `no_quota` / `limited` / `disabled`，通过 `config agent add` 一句话将 `OpenCode`/`dsh` 托管的纯模型接入调度，按需人工覆盖能力校准，并为受影响生态位设定有序替代者。

## 核心架构

1. **极薄大脑 + 外部权威评测 + 唯一路由真相源**：[SKILL.md](SKILL.md) 保持极简且不含具体模型版本号；能力判定遵循「本机 `config rate` 覆盖 > 本机外部权威榜缓存 `benchmark_cache.json` > 仓库内置离线快照 [registry/providers.json](registry/providers.json) > 未知保守档」，个人红线通过 `presets/` + 本机 `policy.json` 叠加。
2. **4 张正交原语卡**：按「产出物 × 写权限」拆分为 [modes/advise.md](modes/advise.md)（判断）、[modes/investigate.md](modes/investigate.md)（证据）、[modes/build.md](modes/build.md)（变更）、[modes/review.md](modes/review.md)（裁决）。
3. **三传输层统一**：T3 Code 原生 `delegate_task`、非 T3 全端 CLI / ACP、以及纯标准库 `urllib.request` 本地零 Token HTTP 推理层。
4. **三层彻底解耦**：
   - **Layer 1（本仓库）**：跨设备通用单一真源；
   - **Layer 2（本机运行态目录，不进 Git、不进云盘）**：保存本机持久化配置（`local_config.json`）、外部权威榜缓存（`benchmark_cache.json`，默认 7 天 TTL，断网自动回退离线快照）、观测与自学习画像（`machine_profile.json`）、临时冷却（`state.json`）及本机激活的策略红线（`policy.json`）；
   - **Layer 3（项目注入 `<project>/.aox/`）**：向上探测遇 `.git` 或云盘根硬止步，只允许叠加项目只读红线、共享台账与联动技能，**禁止覆盖全局模型路由**。

## 快速安装与策略预设

```bash
git clone https://github.com/larkinlai666-cmd/aox.git
```

### Windows (PowerShell)

```powershell
powershell -ExecutionPolicy Bypass -File <aox_dir>/bin/install.ps1
# 可选：同时激活预设策略，并为本机开启 12h 稳定版自动追新（默认仅提示 notify）
powershell -ExecutionPolicy Bypass -File <aox_dir>/bin/install.ps1 -Preset agy-codex-opus -AutoUpdate stable
```

### macOS / Linux

```bash
bash <aox_dir>/bin/install.sh
# 可选：同时激活预设策略，并为本机开启 12h 稳定版自动追新（默认仅提示 notify）
bash <aox_dir>/bin/install.sh --preset agy-codex-opus --auto-update stable
```

## 常用命令

```powershell
# 1. 拉取并查看外部权威评测榜缓存（Epoch ECI + LMArena + Terminal-Bench 4.1，零 Key，平时运行 0 联网）
python -B -X utf8 engine/cli.py bench refresh
python -B -X utf8 engine/cli.py bench show
python -B -X utf8 engine/cli.py bench show <channel>/<model>

# 2. 评估当前设备全部在线模型的智力分级、能力倾向与复杂度隔离边界
python -B -X utf8 engine/cli.py assess
python -B -X utf8 engine/cli.py assess --caps <caps.json>

# 3. 按当前接入的 Agent 与能力分层推演多 Agent 协作最优解，以及运行期额尽一键热故障转移
python -B -X utf8 engine/cli.py plan --task "核心系统架构设计与重构"
python -B -X utf8 engine/cli.py plan --caps <caps.json> --task "核心代码实现与测试"
python -B -X utf8 engine/cli.py failover --failed codex/<model> --reason quota --role builder-deep --caps <caps.json>
python -B -X utf8 engine/cli.py cooldown list
python -B -X utf8 engine/cli.py cooldown clear codex/*

# 4. 本机模型能力手动覆盖（最高优先级：新模型未上榜先升格 / 近期异常踢出复杂工作）
python -B -X utf8 engine/cli.py config rate set <model_id> --intelligence 98 --tendencies reasoning=95,coding=99,search=96 --reason "新模型实测极强"
python -B -X utf8 engine/cli.py config rate set <channel>/<model> --grade C --max-complexity low --reason "仅限轻检索"
python -B -X utf8 engine/cli.py config rate clear <channel>/<model>

# 5. 记录本机无额度/额度紧张接口，并自动或手动设定可替代生态位
python -B -X utf8 engine/cli.py config quota set <provider>/<model> no_quota --reason "无可用额度" --auto-substitute
python -B -X utf8 engine/cli.py config quota set grok/* no_quota --reason "未订阅原生通道"
python -B -X utf8 engine/cli.py config quota set kimi/* limited --reason "额度紧张，仅留中文一手源"
python -B -X utf8 engine/cli.py config niche set advisor codex/* --mode fallback --note "主力督导不可用时由异源旗舰接管"
python -B -X utf8 engine/cli.py config niche set scout-global cursor/* coordinator-native --mode fallback
python -B -X utf8 engine/cli.py config suggest --caps <caps.json> --apply
python -B -X utf8 engine/cli.py config show

# 6. 强 Agent 化多模型壳子登记（例如将 OpenCode / dsh 托管的纯 API 模型一键入列，零密钥落盘）
python -B -X utf8 engine/cli.py config agent add opencode <provider>/<model> --note "由 OpenCode ACP 托管"
python -B -X utf8 engine/cli.py config agent list
python -B -X utf8 engine/cli.py config agent remove opencode <provider>/<model>

# 7. 观测、预设管理、非 T3 多路并发、本地零 Token 卸载、解析与全机体检
python -B -X utf8 engine/cli.py setup
python -B -X utf8 engine/cli.py show
python -B -X utf8 engine/cli.py preset list
python -B -X utf8 engine/cli.py preset apply agy-codex-opus
python -B -X utf8 engine/cli.py local probe
python -B -X utf8 engine/cli.py local batch --input <items.json> --instruction "提取核心结论并输出 JSON"
python -B -X utf8 engine/cli.py resolve --input <caps.json> --roles advisor,builder-fast,review
python -B -X utf8 engine/cli.py sync --apply
python -B -X utf8 engine/cli.py doctor --json

# 8. 跨设备版本自检、五道护栏一键安全升级与可选定时自动追新
python -B -X utf8 engine/cli.py update --check
python -B -X utf8 engine/cli.py update                      # 默认追最新稳定 Release Tag（干净 main + 隔离预检 self-check + ff-only + 自动 sync）
python -B -X utf8 engine/cli.py update --channel main       # 或按需追 origin/main 最新提交
python -B -X utf8 engine/cli.py config auto-update stable   # 本机开启自动追新（notify / stable / main / off）
python -B -X utf8 engine/cli.py update --install-schedule   # 可选：注册本机 12h 轻量定时任务（macOS LaunchAgent / Win 计划任务 / Linux systemd）
python -B -X utf8 engine/cli.py update --uninstall-schedule
```

## 自定义本地模型端点

默认自动探测本机 Ollama（`http://127.0.0.1:11434`）与 LM Studio（`http://127.0.0.1:1234`），超时仅数百毫秒，未部署时静默跳过。也可通过环境变量追加局域网高配 AI 机或自定义 OpenAI 兼容服务端点：

```powershell
$env:AOX_LOCAL_ENDPOINTS = "http://127.0.0.1:8000"
```

## 为任意项目注入私有边界（可选）

在项目根目录创建 `.aox/profile.json`（及可选 `.aox/rules.md`），AOX 开工自动叠加，完全不污染 `aox` 本体：

```json
{
  "schema": "aox-project-profile/4",
  "id": "my-project",
  "title": "示例项目边界",
  "readonly_paths": ["vendor/", "legacy_engine/"],
  "shared_ledgers": ["CHANGELOG.md", "docs/index.json"],
  "linked_skills": ["my-domain-skill"],
  "verify_commands": ["pytest -q"],
  "notes": ["所有路径相对项目根，禁止盘符或用户目录硬编码。"]
}
```

## 升级与数据保鲜机制

- **代码与协议本体（默认只提示 + 本机显式开启五道护栏自动追新）**：
  - 开源默认 `autoUpdate = "notify"`：高频 `assess` / `plan` / `run` **永远 0 联网**，仅读取本机 `update_check.json` 12 小时轻量缓存并透出 `updateNotice`；`aox update --check` 以 3 秒短超时查官方 GitHub Latest Release（断网静默跳过）。
  - 执行 `aox update`（或开启 `aox config auto-update stable` + `aox update --install-schedule` 定期跑 `aox update --auto`）内置 **5 道防爆护栏**：① 脏工作区自动跳过（保护本地开发）；② 非 `main` 分支与非加密/不受信任远端自动跳过；③ 严格 `--ff-only` 追最新主干稳定 Release Tag（支持远端标签重打、绝不强覆盖未推送提交）；④ 合并前先通过 `git archive` 在干净隔离临时目录对目标提交跑 `self-check`，不通过**绝不动 `HEAD`**（免疫仓库内 `__pycache__`/`.venv` 误报，消除硬回滚风险）；⑤ 合并后自动执行 `sync --apply` 同步本机全部技能目录（若局部同步失败返回 `SYNC_PARTIAL` 并在下次 `update` 幂等自愈），Layer 2 本机配置（`local_config.json`、`policy.json`、`benchmark_cache.json`、`state.json`）100% 保留。
- **外部评测榜数据（按需/定时保鲜，只读纯数据）**：运行 `engine/cli.py bench refresh` 从官方零 Key 源刷新本机 `benchmark_cache.json`（默认 7 天 TTL，超时自动退回仓库内置离线快照）；可安全接入定时巡检任务自动保鲜。

## 本地回归测试

```powershell
python -B -X utf8 -m unittest discover -s tests -p "test_*.py" -v
```

## License

Released under the [MIT License](LICENSE).
