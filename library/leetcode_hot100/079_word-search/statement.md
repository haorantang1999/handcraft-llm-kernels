# 79. 单词搜索

> 难度：Medium · 专题：回溯 · Hot 100 出现频率：#103 · [LeetCode 原题](https://leetcode.cn/problems/word-search/)

## 题目描述

给定一个 m×n 的二维字符网格 board 和一个字符串单词 word。如果 word 存在于网格中，返回 true；否则返回 false。单词必须按照字母顺序，通过水平或竖直方向上相邻的单元格内的字母构成，并且同一个单元格内的字母不允许被重复使用。

## 示例

### 示例 1

```text
输入：board=[["A", "B", "C", "E"], ["S", "F", "C", "S"], ["A", "D", "E", "E"]], word="ABCCED"
输出：true
```

### 示例 2

```text
输入：board=[["A", "B", "C", "E"], ["S", "F", "C", "S"], ["A", "D", "E", "E"]], word="SEE"
输出：true
```

### 示例 3

```text
输入：board=[["A", "B", "C", "E"], ["S", "F", "C", "S"], ["A", "D", "E", "E"]], word="ABCB"
输出：false
```

## 输入输出契约

- 核心代码模式：`def exist(board: List[List[str]], word: str) -> bool`

- 参数含义：

  | 参数 | 类型 | 说明 |
  |---|---|---|
  | `board` | `grid` | 字符二维网格 |
  | `word` | `string` | 目标单词 |

- 返回值/原地修改：返回 `bool`：单词是否存在于网格中。

### ACM 模式

```text
输入：
第一行两个整数 m 和 n，表示网格的行数和列数。
接下来 m 行，每行一个长度为 n 的字符串，由英文字母组成。
最后一行一个字符串 word。
输出：
输出 true 或 false，表示单词是否存在于网格中，末尾换行。
```

- 对应文件：`solution_acm.py`（参考实现）、`starter_acm.py`（空白模板）；ACM 用例见 `tests.json` 的 `acm` 字段。

## 数据范围

- 以原题为准（源数据未给出具体数据范围，不在此编造上界）。
