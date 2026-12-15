# 3. 无重复字符的最长子串

> 难度：Medium · 专题：滑动窗口 · Hot 100 出现频率：#1 · [LeetCode 原题](https://leetcode.cn/problems/longest-substring-without-repeating-characters/)

## 题目描述

给定一个字符串 s，请你找出其中不含有重复字符的最长子串的长度。

## 示例

### 示例 1

```text
输入：s="abcabcbb"
输出：3
```

### 示例 2

```text
输入：s="bbbbb"
输出：1
```

### 示例 3

```text
输入：s=""
输出：0
```

## 输入输出契约

- 核心代码模式：`def lengthOfLongestSubstring(s: str) -> int`

- 参数含义：

  | 参数 | 类型 | 说明 |
  |---|---|---|
  | `s` | `string` | 输入字符串 |

- 返回值/原地修改：返回 `int`：最长无重复字符子串的长度。

### ACM 模式

```text
输入：
一行一个字符串 s（可为空，可包含大小写字母、数字与常见符号，不含空格）。
输出：
输出一个整数，表示最长无重复字符子串的长度，末尾换行。
```

- 对应文件：`solution_acm.py`（参考实现）、`starter_acm.py`（空白模板）；ACM 用例见 `tests.json` 的 `acm` 字段。

## 数据范围

- 以原题为准（源数据未给出具体数据范围，不在此编造上界）。
