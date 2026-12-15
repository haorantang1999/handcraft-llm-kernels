# 118. 杨辉三角

> 难度：Easy · 专题：动态规划 · Hot 100 出现频率：#345 · [LeetCode 原题](https://leetcode.cn/problems/pascals-triangle/)

## 题目描述

给定一个非负整数 numRows，生成杨辉三角的前 numRows 行。杨辉三角中，每个数是它左上方和右上方的数的和，每行两端均为 1。返回生成的三角形状二维数组。

## 示例

### 示例 1

```text
输入：numRows=5
输出：[[1], [1, 1], [1, 2, 1], [1, 3, 3, 1], [1, 4, 6, 4, 1]]
```

### 示例 2

```text
输入：numRows=1
输出：[[1]]
```

### 示例 3

```text
输入：numRows=3
输出：[[1], [1, 1], [1, 2, 1]]
```

## 输入输出契约

- 核心代码模式：`def generate(numRows: int) -> List[List[int]]`

- 参数含义：

  | 参数 | 类型 | 说明 |
  |---|---|---|
  | `numRows` | `int` | 需要生成的行数 |

- 返回值/原地修改：返回 `int[][]`：杨辉三角前 numRows 行组成的二维数组。

### ACM 模式

```text
输入：
第一行一个整数 numRows（1 ≤ numRows ≤ 30），表示需要生成的行数。
输出：
输出 numRows 行：第 i 行为杨辉三角第 i 行的整数，空格分隔，每行末尾换行。
```

- 对应文件：`solution_acm.py`（参考实现）、`starter_acm.py`（空白模板）；ACM 用例见 `tests.json` 的 `acm` 字段。

## 数据范围

- 1 ≤ numRows ≤ 30

> 以上约束摘自源题目的 `desc` / ACM 输入说明；未列出的维度以 LeetCode 原题为准。
