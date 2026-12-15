# 560. 和为 K 的子数组

> 难度：Medium · 专题：子串 · Hot 100 出现频率：#86 · [LeetCode 原题](https://leetcode.cn/problems/subarray-sum-equals-k/)

## 题目描述

给你一个整数数组 nums 和一个整数 k，请你统计并返回该数组中和为 k 的连续子数组的个数。

## 示例

### 示例 1

```text
输入：nums=[1, 1, 1], k=2
输出：2
```

### 示例 2

```text
输入：nums=[1, 2, 3], k=3
输出：2
```

### 示例 3

```text
输入：nums=[1, 1], k=0
输出：0
```

## 输入输出契约

- 核心代码模式：`def subarraySum(nums: List[int], k: int) -> int`

- 参数含义：

  | 参数 | 类型 | 说明 |
  |---|---|---|
  | `nums` | `int[]` | 整数数组 |
  | `k` | `int` | 目标值 |

- 返回值/原地修改：返回 `int`：和为 k 的连续子数组的个数。

### ACM 模式

```text
输入：
第一行一个整数 n，表示数组长度。
第二行 n 个整数，表示数组 nums。
第三行一个整数 k。
输出：
输出一个整数，表示和为 k 的连续子数组的个数，末尾换行。
```

- 对应文件：`solution_acm.py`（参考实现）、`starter_acm.py`（空白模板）；ACM 用例见 `tests.json` 的 `acm` 字段。

## 数据范围

- 以原题为准（源数据未给出具体数据范围，不在此编造上界）。
