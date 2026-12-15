# 39. 组合总和

> 难度：Medium · 专题：回溯 · Hot 100 出现频率：#67 · [LeetCode 原题](https://leetcode.cn/problems/combination-sum/)

## 题目描述

给你一个无重复元素的整数数组 candidates 和一个目标整数 target，找出 candidates 中可以使数字和为目标数 target 的所有不同组合，并以列表形式返回。candidates 中的同一个数字可以无限制重复被选取。不同组合指元素构成不同，与元素顺序无关。

## 示例

### 示例 1

```text
输入：candidates=[2, 3, 6, 7], target=7
输出：[[2, 2, 3], [7]]
```

### 示例 2

```text
输入：candidates=[2, 3, 5], target=8
输出：[[2, 2, 2, 2], [2, 3, 3], [3, 5]]
```

### 示例 3

```text
输入：candidates=[2], target=1
输出：[]
```

## 输入输出契约

- 核心代码模式：`def combinationSum(candidates: List[int], target: int) -> List[List[int]]`

- 参数含义：

  | 参数 | 类型 | 说明 |
  |---|---|---|
  | `candidates` | `int[]` | 无重复元素的正整数数组 |
  | `target` | `int` | 目标和 |

- 返回值/原地修改：返回 `int[][]`：所有和为 target 的组合。

### ACM 模式

```text
输入：
第一行两个整数 n 和 target，n 表示候选数组长度。
第二行 n 个整数，表示候选数组 candidates（无重复元素，均为正整数）。
输出：
输出所有和为 target 的组合，每个组合一行，元素之间以空格分隔；无有效组合时，不输出任何内容。组合的顺序任意。
```

- 对应文件：`solution_acm.py`（参考实现）、`starter_acm.py`（空白模板）；ACM 用例见 `tests.json` 的 `acm` 字段。

## 数据范围

- 以原题为准（源数据未给出具体数据范围，不在此编造上界）。
