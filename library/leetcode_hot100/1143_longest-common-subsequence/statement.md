# 1143. 最长公共子序列

> 难度：Medium · 专题：多维动态规划 · Hot 100 出现频率：#32 · [LeetCode 原题](https://leetcode.cn/problems/longest-common-subsequence/)

## 题目描述

给定两个字符串 text1 和 text2，返回这两个字符串的最长公共子序列的长度。子序列是指在不改变字符相对顺序的前提下，从原字符串中删除若干字符（也可以不删除）后得到的新字符串。若不存在公共子序列则返回 0。其中 0 ≤ text1.length, text2.length ≤ 1000。

## 示例

### 示例 1

```text
输入：text1="abcde", text2="ace"
输出：3
```

### 示例 2

```text
输入：text1="abc", text2="abc"
输出：3
```

### 示例 3

```text
输入：text1="abc", text2="def"
输出：0
```

## 输入输出契约

- 核心代码模式：`def longestCommonSubsequence(text1: str, text2: str) -> int`

- 参数含义：

  | 参数 | 类型 | 说明 |
  |---|---|---|
  | `text1` | `string` | 第一个字符串 |
  | `text2` | `string` | 第二个字符串 |

- 返回值/原地修改：返回 `int`：最长公共子序列的长度。

### ACM 模式

```text
输入：
第一行一个字符串 text1（可为空）。
第二行一个字符串 text2（可为空）。
输出：
输出最长公共子序列的长度，末尾换行。
```

- 对应文件：`solution_acm.py`（参考实现）、`starter_acm.py`（空白模板）；ACM 用例见 `tests.json` 的 `acm` 字段。

## 数据范围

- 其中 0 ≤ text1.length, text2.length ≤ 1000

> 以上约束摘自源题目的 `desc` / ACM 输入说明；未列出的维度以 LeetCode 原题为准。
