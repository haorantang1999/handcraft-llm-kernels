# 17. 电话号码的字母组合

> 难度：Medium · 专题：回溯 · Hot 100 出现频率：#198 · [LeetCode 原题](https://leetcode.cn/problems/letter-combinations-of-a-phone-number/)

## 题目描述

给定一个仅包含数字 2-9 的字符串 digits，返回所有它能表示的字母组合。数字与字母的映射与电话按键相同（2 对应 abc，3 对应 def，4 对应 ghi，5 对应 jkl，6 对应 mno，7 对应 pqrs，8 对应 tuv，9 对应 wxyz）。答案可以按任意顺序返回。

## 示例

### 示例 1

```text
输入：digits="23"
输出：["ad", "ae", "af", "bd", "be", "bf", "cd", "ce", "cf"]
```

### 示例 2

```text
输入：digits="2"
输出：["a", "b", "c"]
```

### 示例 3

```text
输入：digits=""
输出：[]
```

## 输入输出契约

- 核心代码模式：`def letterCombinations(digits: str) -> List[str]`

- 参数含义：

  | 参数 | 类型 | 说明 |
  |---|---|---|
  | `digits` | `string` | 仅含数字 2~9 的字符串 |

- 返回值/原地修改：返回 `string[]`：所有可能的字母组合。

### ACM 模式

```text
输入：
第一行一个字符串 digits，仅包含数字 2~9，可以为空（为空时该行是空行）。
输出：
输出所有可能的字母组合，每个组合一行；当 digits 为空时，不输出任何内容。组合的顺序任意。
```

- 对应文件：`solution_acm.py`（参考实现）、`starter_acm.py`（空白模板）；ACM 用例见 `tests.json` 的 `acm` 字段。

## 数据范围

- 以原题为准（源数据未给出具体数据范围，不在此编造上界）。
