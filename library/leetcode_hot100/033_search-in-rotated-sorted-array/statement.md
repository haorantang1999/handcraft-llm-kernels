# 33. 搜索旋转排序数组

> 难度：Medium · 专题：二分查找 · Hot 100 出现频率：#13 · [LeetCode 原题](https://leetcode.cn/problems/search-in-rotated-sorted-array/)

## 题目描述

整数数组 nums 按升序排列，数组中的值互不相同。在传递给函数之前，nums 在预先未知的某个下标 k 上进行了旋转，使数组变为 [nums[k], nums[k+1], ..., nums[n-1], nums[0], nums[1], ..., nums[k-1]]。给你旋转后的数组 nums 和一个整数 target，如果 target 在数组中则返回它的下标，否则返回 -1。请设计时间复杂度为 O(log n) 的算法。

## 示例

### 示例 1

```text
输入：nums=[4, 5, 6, 7, 0, 1, 2], target=0
输出：4
```

### 示例 2

```text
输入：nums=[4, 5, 6, 7, 0, 1, 2], target=3
输出：-1
```

### 示例 3

```text
输入：nums=[1], target=0
输出：-1
```

## 输入输出契约

- 核心代码模式：`def search(nums: List[int], target: int) -> int`

- 参数含义：

  | 参数 | 类型 | 说明 |
  |---|---|---|
  | `nums` | `int[]` | 旋转后的数组 |
  | `target` | `int` | 目标值 |

- 返回值/原地修改：返回 `int`：target 的下标，不存在时为 -1。

### ACM 模式

```text
输入：
第一行一个整数 n，表示数组长度。
第二行 n 个整数，表示旋转后的数组（元素互不相同）。
第三行一个整数 target。
输出：
输出 target 的下标，末尾换行；不存在时输出 -1。
```

- 对应文件：`solution_acm.py`（参考实现）、`starter_acm.py`（空白模板）；ACM 用例见 `tests.json` 的 `acm` 字段。

## 数据范围

- 以原题为准（源数据未给出具体数据范围，不在此编造上界）。
