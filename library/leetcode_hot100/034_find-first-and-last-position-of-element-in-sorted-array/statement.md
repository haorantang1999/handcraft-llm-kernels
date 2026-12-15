# 34. 在排序数组中查找元素的第一个和最后一个位置

> 难度：Medium · 专题：二分查找 · Hot 100 出现频率：#61 · [LeetCode 原题](https://leetcode.cn/problems/find-first-and-last-position-of-element-in-sorted-array/)

## 题目描述

给定一个按照非递减顺序排列的整数数组 nums 和一个目标值 target，请你找出给定目标值在数组中的开始位置和结束位置。如果数组中不存在目标值 target，返回 [-1, -1]。请设计并实现时间复杂度为 O(log n) 的算法。

## 示例

### 示例 1

```text
输入：nums=[5, 7, 7, 8, 8, 10], target=8
输出：[3, 4]
```

### 示例 2

```text
输入：nums=[5, 7, 7, 8, 8, 10], target=6
输出：[-1, -1]
```

### 示例 3

```text
输入：nums=[5, 7, 7, 8, 8, 10], target=5
输出：[0, 0]
```

## 输入输出契约

- 核心代码模式：`def searchRange(nums: List[int], target: int) -> List[int]`

- 参数含义：

  | 参数 | 类型 | 说明 |
  |---|---|---|
  | `nums` | `int[]` | 非降序数组 |
  | `target` | `int` | 目标值 |

- 返回值/原地修改：返回 `int[]`：target 的开始与结束下标，不存在时为 [-1, -1]。

### ACM 模式

```text
输入：
第一行一个整数 n，表示数组长度。
第二行 n 个整数，表示非降序数组 nums（n 可为 0）。
第三行一个整数 target。
输出：
输出两个整数：target 的开始与结束下标，空格分隔，末尾换行；不存在时输出 -1 -1。
```

- 对应文件：`solution_acm.py`（参考实现）、`starter_acm.py`（空白模板）；ACM 用例见 `tests.json` 的 `acm` 字段。

## 数据范围

- 以原题为准（源数据未给出具体数据范围，不在此编造上界）。
