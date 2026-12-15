# LeetCode Hot 100 学习题库

由 `tools/build_hot100_library.py` 从开源仓库 **[Hubert-hwk/hot100-judge](https://github.com/Hubert-hwk/hot100-judge)**
（MIT，commit `038c0b5dd5c8198017ad2c1f1450f94317542d13`）转换生成，共 **100 题**。原始 JSON 快照保存在 `_raw/` 中以便复现。

> 许可证与归属：数据、题解、测试用例均来自上述 MIT 仓库，版权归原作者所有；详见
> [`../sources/hot100/SOURCE.md`](../sources/hot100/SOURCE.md) 与 [`../sources/hot100/LICENSE-MIT.txt`](../sources/hot100/LICENSE-MIT.txt)。
> 本目录仅做格式转换与本地学习用途，不声称内容为原创。

## 目录结构

```text
leetcode_hot100/
├── README.md                     # 本文件
├── _raw/                         # 上游原始 JSON 快照 + LICENSE（用于复现 / 校验）
│   ├── problems.json
│   ├── solutions.json
│   ├── tests.json
│   └── LICENSE
└── <NNN>_<slug>/                 # 100 个题目目录，如 001_two-sum/
    ├── meta.yaml                 # 元数据（id/number/slug/title/difficulty/topics/pattern/source/freq/core/compare/summary）
    ├── statement.md              # 题面（描述、示例、输入输出契约、ACM 规格、数据范围）
    ├── explanation.md            # 题解精讲（初版自动生成；enrichment 可重写）
    ├── solution.py               # Python 参考实现（核心代码模式，逐字保留上游（仅规范末尾换行））
    ├── solution_acm.py           # Python 参考实现（ACM 输入输出模式）
    ├── solution.cpp              # C++ 参考实现（核心代码模式，可选展示）
    ├── starter.py                # Python 空白模板（核心代码模式，含 TODO）
    ├── starter_acm.py            # Python 空白模板（ACM 模式）
└── tests.json                # { "core": [...], "acm": [...] }（core 与上游一致；3 组 ACM 输入本地修正）
```

## 题目 id 与目录名

- item id：`LC` + LeetCode 题号 3 位补零（`LC001` … `LC1143`）。
- 目录名：`<NNN>_<slug>`，`NNN` 为题号 3 位补零，`slug` 取源 `url` 最后一段。
- 专题 `pattern`：17 类（`哈希 / 双指针 / 滑动窗口 / 子串 / 普通数组 / 矩阵 / 链表 / 二叉树 / 图论 / 回溯 / 二分查找 / 栈 / 堆 / 贪心 / 动态规划 / 多维动态规划 / 技巧`），用于学习中心筛选。
- 难度：`简单 → Easy`、`中等 → Medium`、`困难 → Hard`。
- `freq`：源数据的 Hot 100 出现频率（`rank` / `value`）与前 8 家公司。

## 核心代码模式契约

参考实现均为顶层函数（146/155/208/295 为设计类），评测环境在候选代码之前注入：

- `ListNode` / `TreeNode` / `Node`（`Node` 用于 138 随机链表）与常用 `stdlib` / `typing` 导入；
- 参数解码：`list:`（链表）、`cycleList:[[...], pos]`（带环链表）、`tree:[...]`（层序二叉树）、
  `randomList:[[val, random_idx], ...]`、`intersectList:[[...], [...], skipA, skipB]` + 第二参数 `intersectB:`、
  `grid:["11110", ...]`（也兼容二维数组）；其余 JSON 直接使用；
- 返回值序列化：`list` → 数组；`tree` → 层序数组（去尾 `null`）；`randomList` → `[[val, idx], ...]`；
  `void` + `mutates>=0` 取被修改参数序列化结果；`ops` 题按 `{ops, args, expected}` 驱动类实例；
- 浮点比较：任一值为 float 时使用相对容差 `1e-5`；整数严格相等；`bool` 与 `int` 不混用。
- 138 额外检查：返回节点不得复用输入节点（深拷贝检查）。
- `topo_order`：校验输出是 `0..n-1` 的排列且满足先修约束（本批 100 题中暂无题目使用；210 未收录在源数据中）。

`tests.json` 中的 `core` 用例为 `{args, expected}`（ops 题为 `{ops, args, expected}`），
`acm` 用例为 `{input, output}`。**`core` 的 `args/expected` 逐字保留上游数据，未做任何修改**；若候选实现与 `expected`
不一致但题意允许多解，由 `meta.yaml` 的 `compare` 处理。

## compare 模式

| compare | 语义 | 题目 |
|---|---|---|
| `exact`（默认） | 深度严格相等（浮点按容差） | 其余 90 题 |
| `unordered` | 外层列表无序、内层有序 | LC017, LC022, LC039, LC046, LC051, LC078, LC131, LC347 |
| `unordered_deep` | 所有层级列表均无序 | LC015, LC049 |
| `topo_order` | 校验任意合法拓扑序 | 本批无（210 不在源数据中） |

## 本地运行器

```python
from engine.leet_runner import hot100_ids, load_hot100_meta, run_hot100

ids = hot100_ids()                      # ["LC001", ..., "LC1143"]
meta = load_hot100_meta("LC001")        # meta.yaml 的 dict
result = run_hot100("LC001", mode="reference")          # 参考实现，期望 PASSED
result = run_hot100("LC001", code=my_code, mode="candidate")  # 候选代码
```

- 参考实现与候选代码都在一次性子进程 `python -m engine.leet_worker <payload.json>` 中执行；
  父进程不 import 用户代码，硬超时 `timeout_sec + 10s`，默认 `timeout_sec=10.0`。
- 临时文件位于 `.tmp/leet/<uuid>/`，运行结束即清理；调试时可传 `keep=True` 或设置环境变量 `HOT100_KEEP_TMP=1`。
- 返回结构见 `docs/LIBRARY_CONTRACT.md` §2.1：`problem_id / mode / verdict / passed / total / passed_count /
  elapsed_ms / error_summary / cases`；`verdict ∈ {PASSED, WRONG_ANSWER, RUNTIME_ERROR, TIMEOUT, NOT_FOUND, ASSET_ERROR}`。
- 候选代码的 stdout/stderr 被捕获，不会污染结果。

## 生成与校验

```powershell
# 从默认 clone 重新生成（.tmp/repos/Hubert-hwk__hot100-judge；不存在时会提示 clone 命令）
.venv\Scripts\python.exe tools\build_hot100_library.py

# 指定上游目录（仓库根目录或 public/data 目录均可）
.venv\Scripts\python.exe tools\build_hot100_library.py --raw-dir .tmp/repos/Hubert-hwk__hot100-judge

# 校验 100 个目录 + 元数据 + reference 100/100 PASSED
.venv\Scripts\python.exe tools\validate_hot100.py
```

- 重建时默认**保留内容与初始草稿不同的 `explanation.md`**（即已被 enrichment 重写或人工修改的版本），
  仅当文件缺失或内容仍等于初始草稿时才写入；如需强制覆盖，加 `--force-explanations`。
- `explanation.md` 初版由上游 `explain` 与参考解注释自动整理，**不编造事实**；精讲重写由 enrichment 负责。

## 已知数据问题与约定（重要）

1. **LC023 合并 K 个升序链表**：源 `core.params[0].type` 为 `string[]`，测试参数是
   `["list:[1,4,5]", ...]`。为兼容上游 Python 驱动的语义，运行器会对列表元素递归解码 `list:` 字符串，
   因此候选函数实际收到 `List[ListNode]`；参考实现同时兼容节点与字符串。
2. **LC141 / LC142 环形链表**：`params[0].type` 为 `list`，但测试值使用 `cycleList:[[...], pos]`；
   运行器按值前缀解码，构造可能带环的链表。LC142 按源数据约定返回环入口**节点值**（无环返回 `-1`）。
3. **LC160 相交链表**：类型为 `list`，值使用 `intersectList:`（A 链）与 `intersectB:`（B 链），
   两条链真正共享尾部节点；参考实现返回相交节点。
4. **LC236 最近公共祖先**：`p`、`q` 以节点值（`int`）传入，返回祖先节点值（源数据约定）。
5. **LC138 随机链表的复制**：运行器额外做深拷贝检查，返回节点与输入节点共享引用即判该用例失败。
6. **LC005 最长回文子串 / LC108 有序数组转 BST**：题意允许多个合法输出，但源 `expected` 只取一种
   （`"bab"` / 取 `mid=(l+r)//2` 的建树结果），契约提供的 4 种 `compare` 无法表达等价性，故保持 `exact`。
   这是源数据/评测模式的已知限制，后续若扩展 `compare` 可改为等价判定。
7. **LC051 N 皇后**：各方案之间顺序不唯一 → `unordered`（棋盘内行顺序必须一致）。
8. **未收录题目**：契约举例中的 210（课程表 II）、47（全排列 II）、90（子集 II）、212（单词搜索 II）、
   301（删除无效括号）不在源仓库的 100 题中；运行器仍实现了 `topo_order` 模式以备后续补充。
9. **LC023 / LC141 / LC142 / LC160 等特殊编码**已在 `statement.md` 与 `explanation.md` 中向学习者说明。
10. `solution.cpp` 仅作展示；本地运行器只执行 Python 核心代码模式（`solution.py` / 候选代码）。
11. **3 组树类 ACM 用例本地修正**：LC094 / LC104 / LC101 的上游 ACM 输入第一行 `n` 少写了 token 数
    （树类 ACM 参考解按「`n` = 第二行层序 token 数，含 `null`」读取），会导致示例被静默截断。
    本地已修正 `tests.json`（及 `_raw/tests.json`）中的 `n` 与对应输出：LC094 `4\\n1 null 2 3` → `1 3 2`、
    LC104 `3\\n1 null 2` → `2`、LC101 `7\\n1 2 2 null 3 null 3` → `false`；**core 用例与 expected 未动**。
    详见 [`../sources/hot100/SOURCE.md`](../sources/hot100/SOURCE.md)。
