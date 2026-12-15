# 5. 最长回文子串

> 难度：Medium · 专题：多维动态规划 · Hot 100 出现频率：#9 · [LeetCode 原题](https://leetcode.cn/problems/longest-palindromic-substring/)

## 题目描述

给你一个字符串 s，找出其中最长的回文子串。如果存在多个长度相同的最长回文子串，返回任意一个即可。其中 1 ≤ s.length ≤ 1000。

## 示例

### 示例 1

```text
输入：s="babad"
输出："bab"
```

### 示例 2

```text
输入：s="cbbd"
输出："bb"
```

### 示例 3

```text
输入：s="a"
输出："a"
```

## 输入输出契约

- 核心代码模式：`def longestPalindrome(s: str) -> str`

- 参数含义：

  | 参数 | 类型 | 说明 |
  |---|---|---|
  | `s` | `string` | 输入字符串 |

- 返回值/原地修改：返回 `string`：最长回文子串。

### ACM 模式

```text
输入：
一行一个字符串 s（1 ≤ |s| ≤ 1000）。
输出：
输出 s 的一个最长回文子串，末尾换行。
```

- 对应文件：`solution_acm.py`（参考实现）、`starter_acm.py`（空白模板）；ACM 用例见 `tests.json` 的 `acm` 字段。

## 数据范围

- 其中 1 ≤ s.length ≤ 1000
- 1 ≤ |s| ≤ 1000

> 以上约束摘自源题目的 `desc` / ACM 输入说明；未列出的维度以 LeetCode 原题为准。
