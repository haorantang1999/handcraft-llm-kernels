# 1. 两数之和

> 难度：Easy · 专题：哈希 · Hot 100 出现频率：#14 · [LeetCode 原题](https://leetcode.cn/problems/two-sum/)

## 题目描述

给定一个整数数组 nums 和一个整数目标值 target，请你在该数组中找出和为目标值 target 的那两个整数，并返回它们的数组下标。你可以假设每种输入只会对应一个答案，且同一个元素不能使用两次。

## 示例

### 示例 1

```text
输入：nums=[2, 7, 11, 15], target=9
输出：[0, 1]
```

### 示例 2

```text
输入：nums=[3, 2, 4], target=6
输出：[1, 2]
```

### 示例 3

```text
输入：nums=[3, 3], target=6
输出：[0, 1]
```

## 输入输出契约

- 核心代码模式：`def twoSum(nums: List[int], target: int) -> List[int]`

- 参数含义：

  | 参数 | 类型 | 说明 |
  |---|---|---|
  | `nums` | `int[]` | 整数数组 |
  | `target` | `int` | 目标值 |

- 返回值/原地修改：返回 `int[]`：两个下标的数组。

### ACM 模式

```text
输入：
第一行一个整数 n，表示数组长度。
第二行 n 个整数，表示数组 nums。
第三行一个整数 target。
输出：
输出两个整数下标，空格分隔，末尾换行。
```

- 对应文件：`solution_acm.py`（参考实现）、`starter_acm.py`（空白模板）；ACM 用例见 `tests.json` 的 `acm` 字段。

## 数据范围

- 以原题为准（源数据未给出具体数据范围，不在此编造上界）。
