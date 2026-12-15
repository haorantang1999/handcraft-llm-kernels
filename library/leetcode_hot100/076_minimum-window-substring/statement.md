# 76. 最小覆盖子串

> 难度：Hard · 专题：滑动窗口 · Hot 100 出现频率：#50 · [LeetCode 原题](https://leetcode.cn/problems/minimum-window-substring/)

## 题目描述

给你一个字符串 s 和一个字符串 t，请返回 s 中涵盖 t 全部字符的最小子串。如果 s 中不存在这样的子串，则返回空字符串。注意 t 中重复的字符也需要被覆盖。

## 示例

### 示例 1

```text
输入：s="ADOBECODEBANC", t="ABC"
输出："BANC"
```

### 示例 2

```text
输入：s="a", t="aa"
输出：""
```

### 示例 3

```text
输入：s="ab", t="b"
输出："b"
```

## 输入输出契约

- 核心代码模式：`def minWindow(s: str, t: str) -> str`

- 参数含义：

  | 参数 | 类型 | 说明 |
  |---|---|---|
  | `s` | `string` | 原字符串 |
  | `t` | `string` | 目标字符串 |

- 返回值/原地修改：返回 `string`：最短覆盖子串；不存在则返回空字符串。

### ACM 模式

```text
输入：
第一行一个字符串 s。
第二行一个字符串 t。
输出：
输出 s 中涵盖 t 所有字符的最短子串；若不存在则输出空行。
```

- 对应文件：`solution_acm.py`（参考实现）、`starter_acm.py`（空白模板）；ACM 用例见 `tests.json` 的 `acm` 字段。

## 数据范围

- 以原题为准（源数据未给出具体数据范围，不在此编造上界）。
