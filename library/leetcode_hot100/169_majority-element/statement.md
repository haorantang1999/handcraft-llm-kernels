# 169. 多数元素

> 难度：Easy · 专题：技巧 · Hot 100 出现频率：#98 · [LeetCode 原题](https://leetcode.cn/problems/majority-element/)

## 题目描述

给定一个大小为 n 的数组 nums，返回其中的多数元素。多数元素是指在数组中出现次数大于 ⌊n/2⌋ 的元素。你可以假设给定的数组非空，并且总是存在多数元素。

## 示例

### 示例 1

```text
输入：nums=[3, 2, 3]
输出：3
```

### 示例 2

```text
输入：nums=[2, 2, 1, 1, 1, 2, 2]
输出：2
```

### 示例 3

```text
输入：nums=[5]
输出：5
```

## 输入输出契约

- 核心代码模式：`def majorityElement(nums: List[int]) -> int`

- 参数含义：

  | 参数 | 类型 | 说明 |
  |---|---|---|
  | `nums` | `int[]` | 整数数组 |

- 返回值/原地修改：返回 `int`：多数元素。

### ACM 模式

```text
输入：
第一行一个整数 n（1 ≤ n ≤ 5×10^4）。
第二行 n 个整数，表示数组 nums。
输出：
输出多数元素的值，末尾换行。
```

- 对应文件：`solution_acm.py`（参考实现）、`starter_acm.py`（空白模板）；ACM 用例见 `tests.json` 的 `acm` 字段。

## 数据范围

- 1 ≤ n ≤ 5×10^4

> 以上约束摘自源题目的 `desc` / ACM 输入说明；未列出的维度以 LeetCode 原题为准。
