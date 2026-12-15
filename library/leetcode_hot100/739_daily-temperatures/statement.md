# 739. 每日温度

> 难度：Medium · 专题：栈 · Hot 100 出现频率：#102 · [LeetCode 原题](https://leetcode.cn/problems/daily-temperatures/)

## 题目描述

给定一个整数数组 temperatures 表示每天的温度，返回一个等长数组 answer，其中 answer[i] 表示在第 i 天之后需要等待多少天才会出现更高的温度。如果之后不会有更高的温度，则 answer[i] = 0。

## 示例

### 示例 1

```text
输入：temperatures=[73, 74, 75, 71, 69, 72, 76, 73]
输出：[1, 1, 4, 2, 1, 1, 0, 0]
```

### 示例 2

```text
输入：temperatures=[30]
输出：[0]
```

### 示例 3

```text
输入：temperatures=[89, 62, 70, 58, 47]
输出：[0, 1, 0, 0, 0]
```

## 输入输出契约

- 核心代码模式：`def dailyTemperatures(temperatures: List[int]) -> List[int]`

- 参数含义：

  | 参数 | 类型 | 说明 |
  |---|---|---|
  | `temperatures` | `int[]` | 每日温度数组 |

- 返回值/原地修改：返回 `int[]`：每个位置需要等待的天数数组。

### ACM 模式

```text
输入：
第一行一个整数 n，表示天数。
第二行 n 个整数，表示每天的华氏温度。
输出：
输出 n 个整数，表示每个位置需要等待的天数，没有更高温度记为 0，空格分隔，末尾换行。
```

- 对应文件：`solution_acm.py`（参考实现）、`starter_acm.py`（空白模板）；ACM 用例见 `tests.json` 的 `acm` 字段。

## 数据范围

- 以原题为准（源数据未给出具体数据范围，不在此编造上界）。
