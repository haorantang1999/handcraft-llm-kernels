# 208. 实现 Trie

> 难度：Medium · 专题：图论 · Hot 100 出现频率：#141 · [LeetCode 原题](https://leetcode.cn/problems/implement-trie-prefix-tree/)

## 题目描述

Trie（前缀树）是一种树形数据结构，用于高效地存储和检索字符串数据集中的键。请你实现 Trie 类：insert(word) 向字典树中插入单词；search(word) 返回单词是否在字典树中；startsWith(prefix) 返回是否存在以该前缀开头的单词。所有输入均由小写英文字母组成。

## 示例

### 示例 1

```text
输入：
["Trie", "insert", "search", "search", "startsWith", "insert", "search"]
[[], ["apple"], ["apple"], ["app"], ["app"], ["app"], ["app"]]
输出：
[null, null, true, false, true, null, true]
```

### 示例 2

```text
输入：
["Trie", "insert", "search", "search", "startsWith", "search"]
[[], ["hello"], ["hell"], ["hello"], ["hell"], ["hello"]]
输出：
[null, null, false, true, true, true]
```

## 输入输出契约

- 核心代码模式：实现设计类 `Trie`（ops 题型，按操作序列驱动）。
- 参数与返回：

  | 操作 | 参数 | 返回值 |
  |---|---|---|
  | `Trie(...)`（构造） | 无 | `null`（构造记为空） |
  | `insert(...)` | `arg0`（string） | `void` |
  | `search(...)` | `arg0`（string） | `bool` |
  | `startsWith(...)` | `arg0`（string） | `bool` |

- 返回值/驱动方式：每个用例依次执行构造与各方法调用，`void` 方法在结果数组中记为 `null`；浮点返回值按 `1e-5` 相对容差比较。

### ACM 模式

```text
输入：
第一行一个整数 m，表示操作次数。
接下来 m 行，每行一个操作：insert 后跟一个单词，或 search 后跟一个单词，或 startsWith 后跟一个前缀。所有单词由小写英文字母组成。
输出：
按顺序输出所有 search 与 startsWith 操作的结果，每个一行，结果为 true 或 false。
```

- 对应文件：`solution_acm.py`（参考实现）、`starter_acm.py`（空白模板）；ACM 用例见 `tests.json` 的 `acm` 字段。

## 数据范围

- 以原题为准（源数据未给出具体数据范围，不在此编造上界）。
