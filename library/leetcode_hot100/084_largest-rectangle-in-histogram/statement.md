# 84. 柱状图中最大的矩形

> 难度：Hard · 专题：栈 · Hot 100 出现频率：#190 · [LeetCode 原题](https://leetcode.cn/problems/largest-rectangle-in-histogram/)

## 题目描述

给定 n 个非负整数，用来表示柱状图中各个柱子的高度，每个柱子彼此相邻且宽度为 1。求在该柱状图中，能够勾勒出来的矩形的最大面积。

## 示例

### 示例 1

```text
输入：heights=[2, 1, 5, 6, 2, 3]
输出：10
```

### 示例 2

```text
输入：heights=[2]
输出：2
```

### 示例 3

```text
输入：heights=[2, 4, 4, 2]
输出：8
```

## 输入输出契约

- 核心代码模式：`def largestRectangleArea(heights: List[int]) -> int`

- 参数含义：

  | 参数 | 类型 | 说明 |
  |---|---|---|
  | `heights` | `int[]` | 柱子高度数组 |

- 返回值/原地修改：返回 `int`：最大矩形面积。

### ACM 模式

```text
输入：
第一行一个整数 n，表示柱子的数量。
第二行 n 个整数，表示每个柱子的高度。
输出：
输出柱状图中最大矩形面积，末尾换行。
```

- 对应文件：`solution_acm.py`（参考实现）、`starter_acm.py`（空白模板）；ACM 用例见 `tests.json` 的 `acm` 字段。

## 数据范围

- 以原题为准（源数据未给出具体数据范围，不在此编造上界）。
