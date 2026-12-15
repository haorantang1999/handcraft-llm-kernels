# 215. 数组中的第 K 个最大元素

> 难度：Medium · 专题：堆 · Hot 100 出现频率：#4 · [LeetCode 原题](https://leetcode.cn/problems/kth-largest-element-in-an-array/)

## 题目描述

给定整数数组 nums 和整数 k，返回数组中第 k 个最大的元素。注意需要找的是排序后第 k 个最大的元素，而不是第 k 个不同的元素。

## 示例

### 示例 1

```text
输入：nums=[3, 2, 1, 5, 6, 4], k=2
输出：5
```

### 示例 2

```text
输入：nums=[3, 2, 3, 1, 2, 4, 5, 5, 6], k=4
输出：4
```

### 示例 3

```text
输入：nums=[3], k=1
输出：3
```

## 输入输出契约

- 核心代码模式：`def findKthLargest(nums: List[int], k: int) -> int`

- 参数含义：

  | 参数 | 类型 | 说明 |
  |---|---|---|
  | `nums` | `int[]` | 整数数组 |
  | `k` | `int` | 第 k 大 |

- 返回值/原地修改：返回 `int`：第 k 大的元素。

### ACM 模式

```text
输入：
第一行两个整数 n 和 k，分别表示数组长度与要找的第 k 大。
第二行 n 个整数，表示数组 nums。
输出：
输出数组中第 k 大的元素，末尾换行。
```

- 对应文件：`solution_acm.py`（参考实现）、`starter_acm.py`（空白模板）；ACM 用例见 `tests.json` 的 `acm` 字段。

## 数据范围

- 以原题为准（源数据未给出具体数据范围，不在此编造上界）。
