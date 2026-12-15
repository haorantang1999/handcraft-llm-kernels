# 394. 字符串解码

> 难度：Medium · 专题：栈 · Hot 100 出现频率：#62 · [LeetCode 原题](https://leetcode.cn/problems/decode-string/)

## 题目描述

给定一个经过编码的字符串 s，编码规则为 k[encoded_string]，表示方括号内部的字符串重复 k 次，其中 k 为正整数且可为多位。可以认为输入总是合法、无多余空白。请返回解码后的字符串。

## 示例

### 示例 1

```text
输入：s="3[a]2[bc]"
输出："aaabcbc"
```

### 示例 2

```text
输入：s="3[a2[c]]"
输出："accaccacc"
```

### 示例 3

```text
输入：s="2[abc]3[cd]ef"
输出："abcabccdcdcdef"
```

## 输入输出契约

- 核心代码模式：`def decodeString(s: str) -> str`

- 参数含义：

  | 参数 | 类型 | 说明 |
  |---|---|---|
  | `s` | `string` | 编码字符串 |

- 返回值/原地修改：返回 `string`：解码后的字符串。

### ACM 模式

```text
输入：
第一行一个字符串 s，仅包含小写字母、数字和方括号 []，表示需要解码的编码串。
输出：
输出解码后的字符串，末尾换行。
```

- 对应文件：`solution_acm.py`（参考实现）、`starter_acm.py`（空白模板）；ACM 用例见 `tests.json` 的 `acm` 字段。

## 数据范围

- 以原题为准（源数据未给出具体数据范围，不在此编造上界）。
