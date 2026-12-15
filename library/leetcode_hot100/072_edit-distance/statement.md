# 72. 编辑距离

> 难度：Medium · 专题：多维动态规划 · Hot 100 出现频率：#29 · [LeetCode 原题](https://leetcode.cn/problems/edit-distance/)

## 题目描述

给你两个单词 word1 和 word2，请返回将 word1 转换成 word2 所使用的最少操作数。你可以对一个单词进行插入一个字符、删除一个字符或替换一个字符这三种操作。其中 0 ≤ word1.length, word2.length ≤ 500。

## 示例

### 示例 1

```text
输入：word1="horse", word2="ros"
输出：3
```

### 示例 2

```text
输入：word1="intention", word2="execution"
输出：5
```

### 示例 3

```text
输入：word1="a", word2="b"
输出：1
```

## 输入输出契约

- 核心代码模式：`def minDistance(word1: str, word2: str) -> int`

- 参数含义：

  | 参数 | 类型 | 说明 |
  |---|---|---|
  | `word1` | `string` | 第一个单词 |
  | `word2` | `string` | 第二个单词 |

- 返回值/原地修改：返回 `int`：最小编辑距离。

### ACM 模式

```text
输入：
第一行一个字符串 word1（可为空）。
第二行一个字符串 word2（可为空）。
输出：
输出最小编辑距离，末尾换行。
```

- 对应文件：`solution_acm.py`（参考实现）、`starter_acm.py`（空白模板）；ACM 用例见 `tests.json` 的 `acm` 字段。

## 数据范围

- 其中 0 ≤ word1.length, word2.length ≤ 500

> 以上约束摘自源题目的 `desc` / ACM 输入说明；未列出的维度以 LeetCode 原题为准。
