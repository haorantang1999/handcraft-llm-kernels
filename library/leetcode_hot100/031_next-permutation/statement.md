# 31. 下一个排列

> 难度：Medium · 专题：技巧 · Hot 100 出现频率：#49 · [LeetCode 原题](https://leetcode.cn/problems/next-permutation/)

## 题目描述

整数数组的下一个排列是指其整数的下一个字典序更大的排列。给你一个整数数组 nums，请原地修改它，将其重排为下一个更大的排列；若不存在下一个更大的排列，则将数组重排为最小的排列（即升序排列）。其中 1 ≤ nums.length ≤ 100。

## 示例

### 示例 1

```text
输入：nums=[1, 2, 3]
输出：[1, 3, 2]
```

### 示例 2

```text
输入：nums=[3, 2, 1]
输出：[1, 2, 3]
```

### 示例 3

```text
输入：nums=[1]
输出：[1]
```

## 输入输出契约

- 核心代码模式：`def nextPermutation(nums: List[int]) -> None`

- 参数含义：

  | 参数 | 类型 | 说明 |
  |---|---|---|
  | `nums` | `int[]` | 整数数组 |

- 返回值/原地修改：无返回值（`void`）；原地修改第 1 个参数 `nums`（`int[]`），评测比较修改后的 `nums`。

### ACM 模式

```text
输入：
第一行一个整数 n（1 ≤ n ≤ 100）。
第二行 n 个整数，表示数组 nums。
输出：
输出下一个排列对应的数组，空格分隔，末尾换行。
```

- 对应文件：`solution_acm.py`（参考实现）、`starter_acm.py`（空白模板）；ACM 用例见 `tests.json` 的 `acm` 字段。

## 数据范围

- 其中 1 ≤ nums.length ≤ 100
- 1 ≤ n ≤ 100

> 以上约束摘自源题目的 `desc` / ACM 输入说明；未列出的维度以 LeetCode 原题为准。
