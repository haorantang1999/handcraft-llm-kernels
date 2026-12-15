# 416. 分割等和子集

> 难度：Medium · 专题：动态规划 · Hot 100 出现频率：#175 · [LeetCode 原题](https://leetcode.cn/problems/partition-equal-subset-sum/)

## 题目描述

给你一个只包含正整数的非空数组 nums。请判断是否可以将这个数组分割成两个子集，使得两个子集的元素和相等。若数组为空，按题意视为可以分割（返回 true）。

## 示例

### 示例 1

```text
输入：nums=[1, 5, 11, 5]
输出：true
```

### 示例 2

```text
输入：nums=[1, 2, 3, 5]
输出：false
```

### 示例 3

```text
输入：nums=[1]
输出：false
```

## 输入输出契约

- 核心代码模式：`def canPartition(nums: List[int]) -> bool`

- 参数含义：

  | 参数 | 类型 | 说明 |
  |---|---|---|
  | `nums` | `int[]` | 正整数数组 |

- 返回值/原地修改：返回 `bool`：能否分割成两个和相等的子集。

### ACM 模式

```text
输入：
第一行一个整数 n，表示数组长度。
第二行 n 个整数，表示数组 nums。
输出：
输出 true 或 false，表示能否分割成两个和相等的子集，末尾换行。
```

- 对应文件：`solution_acm.py`（参考实现）、`starter_acm.py`（空白模板）；ACM 用例见 `tests.json` 的 `acm` 字段。

## 数据范围

- 以原题为准（源数据未给出具体数据范围，不在此编造上界）。
