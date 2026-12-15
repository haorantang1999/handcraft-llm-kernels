# 238. 除自身以外数组的乘积

> 难度：Medium · 专题：普通数组 · Hot 100 出现频率：#277 · [LeetCode 原题](https://leetcode.cn/problems/product-of-array-except-self/)

## 题目描述

给你一个整数数组 nums，请返回数组 answer，其中 answer[i] 等于 nums 中除 nums[i] 之外其余各元素的乘积。题目数据保证数组 nums 的任意前缀或后缀的乘积都在 32 位整数范围内。请使用 O(n) 时间且不使用除法完成。

## 示例

### 示例 1

```text
输入：nums=[1, 2, 3, 4]
输出：[24, 12, 8, 6]
```

### 示例 2

```text
输入：nums=[-1, 1, 0, -3, 3]
输出：[0, 0, 9, 0, 0]
```

### 示例 3

```text
输入：nums=[0, 0, 0]
输出：[0, 0, 0]
```

## 输入输出契约

- 核心代码模式：`def productExceptSelf(nums: List[int]) -> List[int]`

- 参数含义：

  | 参数 | 类型 | 说明 |
  |---|---|---|
  | `nums` | `int[]` | 整数数组 |

- 返回值/原地修改：返回 `int[]`：除自身以外数组的乘积。

### ACM 模式

```text
输入：
第一行一个整数 n，表示数组长度。
第二行 n 个整数，表示数组 nums。
输出：
输出除自身以外数组的乘积，空格分隔，末尾换行。
```

- 对应文件：`solution_acm.py`（参考实现）、`starter_acm.py`（空白模板）；ACM 用例见 `tests.json` 的 `acm` 字段。

## 数据范围

- 题目数据保证数组 nums 的任意前缀或后缀的乘积都在 32 位整数范围内

> 以上约束摘自源题目的 `desc` / ACM 输入说明；未列出的维度以 LeetCode 原题为准。
