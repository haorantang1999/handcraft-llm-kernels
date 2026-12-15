# Hot 100 题库来源与转换说明

## 来源

| 项目 | 内容 |
|---|---|
| 上游仓库 | `Hubert-hwk/hot100-judge`（https://github.com/Hubert-hwk/hot100-judge） |
| 许可证 | **MIT**（Copyright (c) 2025 Hubert-hwk），全文见 `LICENSE-MIT.txt` |
| commit | `038c0b5dd5c8198017ad2c1f1450f94317542d13` |
| 抓取日期 | 2026-12-15 |
| 上游文件 | `public/data/problems.json`、`public/data/solutions.json`、`public/data/tests.json` |
| 本地原始快照 | `library/leetcode_hot100/_raw/{problems,solutions,tests}.json` 与 `_raw/LICENSE` |
| 转换脚本 | `tools/build_hot100_library.py` |
| 校验脚本 | `tools/validate_hot100.py` |

上游仓库是一个 LeetCode Hot 100 本地刷题台（MIT），包含 100 道中文题面、`acm` / `core` 两套参考解、
Python3 / C++ 模板与测试用例。本目录把其中的数据转换为学习中心资产：

- 每题一个目录 `library/leetcode_hot100/<NNN>_<slug>/`；
- 元数据写入 `meta.yaml`（id / number / slug / title / difficulty / topics / pattern / source / freq / core / compare / summary）；
- 题面写入 `statement.md`，初版精讲写入 `explanation.md`（后续由 enrichment 重写）；
- 参考解、模板、测试分别写入 `solution.py`、`solution_acm.py`、`solution.cpp`、`starter.py`、`starter_acm.py`、`tests.json`。

## 转换说明

1. **id**：`LC` + LeetCode 题号 3 位补零；目录名 `<NNN>_<slug>`，`slug` 取源 `url` 最后一段。
2. **difficulty**：`简单 → Easy`、`中等 → Medium`、`困难 → Hard`。
3. **topics**：源 `topic` 按 `/` 拆分。
4. **pattern**：按学习中心 17 类专题人工映射（`tools/build_hot100_library.py` 中的 `PATTERN_BY_NUMBER`）。
5. **freq**：保留 `rank`、`value` 与前 8 家公司名（源 `freq.companies` 为对象数组，取 `name`）。
6. **core**：保留源 `core` 的 `kind/className/method/params/returns/mutates`（ops 题保留 `ops.constructor` 与
   `ops.methods`，去掉展示用模板/描述）。
7. **solution.py / solution_acm.py / solution.cpp / starter.py / starter_acm.py**：**逐字保留上游代码**（仅规范末尾换行），
   未修改算法。上游所有涉及链表/树/随机链表的参考解都已带有「ListNode/TreeNode/Node 由评测环境提供」的注释。
8. **tests.json**：`{ "core": [...], "acm": [...] }` 保留上游内容；**未修改任何 core expected**。
   仅对 3 组树类 ACM 用例的 `n`（应为层序 token 数，含 `null`）做了本地修正，详见「已知数据问题与本地修正」。
9. **statement.md / explanation.md**：自动生成；`explain` 与参考解注释原文均保留在 `explanation.md` 中，
   不编造数据范围与复杂度；源数据无约束时写「以原题为准」。
10. **compare**：默认 `exact`；多解题目按契约 §2.2 设置为 `unordered` / `unordered_deep`（见下表）。

## compare 模式分配

| compare | 题号 | 说明 |
|---|---|---|
| `unordered` | LC017, LC022, LC039, LC046, LC051, LC078, LC131, LC347 | 外层顺序不唯一，内层顺序固定 |
| `unordered_deep` | LC015, LC049 | 外层与内层顺序均不唯一 |
| `topo_order` | （本批无） | 运行器已实现；210 未收录在源数据中 |
| `exact` | 其余 90 题 | 深度严格相等（浮点 1e-5 相对容差） |

其中 LC051（N 皇后）不在契约举例清单里，但各方案顺序确实不唯一，且 `unordered` 语义恰好匹配，故一并设置。

## 已知数据问题与本地修正

- **本地修正（3 组 ACM 用例；上游 `n` 与层序 token 数不一致）**：
  - `LC094`：`3\n1 null 2 3\n` → `4\n1 null 2 3\n`，输出 `1 2` → `1 3 2`；
  - `LC104`：`2\n1 null 2\n` → `3\n1 null 2\n`，输出 `1` → `2`；
  - `LC101`：`5\n1 2 2 null 3 null 3\n` → `7\n1 2 2 null 3 null 3\n`，输出 `false` 不变。
  树类题 ACM 参考解均按「第一行 n = 第二行 token 数（含 null）」读取；以上 3 组上游少写了 `n`，导致示例被静默截断。
  本地修正同时写入各题目 `tests.json` 与 `_raw/tests.json`，**core 用例与所有 core expected 完全未改**；修正后的 ACM 输出已用 `solution_acm.py` 逐条实测。

- **LC023**：`core.params[0].type` 为 `string[]`，但元素值是 `"list:[...]"` 描述字符串；上游 Python 驱动会递归把
  列表元素解码为 `ListNode`，本运行器保持同一语义；参考实现同时兼容字符串与节点。
- **LC141 / LC142**：参数类型 `list`，测试值使用 `cycleList:`；LC142 返回环入口节点值（无环 `-1`）。
- **LC160**：使用 `intersectList:` + `intersectB:`；两条链共享尾部节点。
- **LC236**：`p`/`q` 为 `int`（节点值），与 LeetCode 原题签名的节点对象不同；源题解按值实现。
- **LC138**：上游未做深拷贝检查；按 `docs/LIBRARY_CONTRACT.md` §2.2 第 6 条，本地运行器额外检查返回节点不得与输入共享对象引用。
- **LC005 / LC108**：存在多种合法输出，但源 `expected` 只取一种；契约的 4 种 `compare` 无法表达等价性，保持 `exact`。
  这是已知限制（LC005 题目本身声明「返回任意一个」）；后续若扩展 compare 模式可进一步放宽。
- **LC062 / LC064 / LC072 等复杂度标注差异**：`explanation.md` 的复杂度优先采用参考解注释（与 Python `solution.py` 实现一致），
  例如 LC062/LC064/LC072 的 Python 参考解使用完整二维 DP，空间为 O(m·n)，而非上游 `explain` 里针对 C++ 滚动数组的 O(n)/O(1)。
- **未收录**：契约提到的 210、47、90、212、301 不在源仓库 100 题中。

## 许可与归属

- 本目录及 `library/leetcode_hot100/` 下的题面、题解、模板、测试数据均来自 `Hubert-hwk/hot100-judge`（MIT）。
- MIT 许可证要求保留版权声明与许可声明：`LICENSE-MIT.txt` 为上游 `LICENSE` 全文，`library/leetcode_hot100/_raw/LICENSE` 为同一份副本。
- 内容仅用于本地个人学习；转换脚本与运行器为本项目新增代码，不改变上游内容的版权归属。
