# 35. 搜索插入位置

> 难度：Easy · 专题：二分查找 · Hot 100 出现频率：#395 · [LeetCode 原题](https://leetcode.cn/problems/search-insert-position/)

## 题目描述

给定一个排序数组 nums 和一个目标值 target，请在数组中找到目标值并返回其下标。如果目标值不存在于数组中，返回它将会被按顺序插入的位置下标。数组中的元素互不相同，且长度至少为 1。请实现时间复杂度为 O(log n) 的算法。

## 示例

### 示例 1

```text
输入：nums=[1, 3, 5, 6], target=5
输出：2
```

### 示例 2

```text
输入：nums=[1, 3, 5, 6], target=2
输出：1
```

### 示例 3

```text
输入：nums=[1, 3, 5, 6], target=7
输出：4
```

## 输入输出契约

- 核心代码模式：`def searchInsert(nums: List[int], target: int) -> int`

- 参数含义：

  | 参数 | 类型 | 说明 |
  |---|---|---|
  | `nums` | `int[]` | 升序数组 |
  | `target` | `int` | 目标值 |

- 返回值/原地修改：返回 `int`：target 所在或应插入位置的下标。

### ACM 模式

```text
输入：
第一行一个整数 n，表示数组长度。
第二行 n 个整数，表示升序数组 nums。
第三行一个整数 target。
输出：
输出 target 所在或应插入位置的下标，末尾换行。
```

- 对应文件：`solution_acm.py`（参考实现）、`starter_acm.py`（空白模板）；ACM 用例见 `tests.json` 的 `acm` 字段。

## 数据范围

- 以原题为准（源数据未给出具体数据范围，不在此编造上界）。
