# 121. 买卖股票的最佳时机

> 难度：Easy · 专题：贪心 · Hot 100 出现频率：#18 · [LeetCode 原题](https://leetcode.cn/problems/best-time-to-buy-and-sell-stock/)

## 题目描述

给定数组 prices，prices[i] 表示第 i 天的股票价格。只能选择某一天买入并在之后的某一天卖出，设计算法计算能获取的最大利润。如果无法获得任何利润，返回 0。

## 示例

### 示例 1

```text
输入：prices=[7, 1, 5, 3, 6, 4]
输出：5
```

### 示例 2

```text
输入：prices=[7, 6, 4, 3, 1]
输出：0
```

### 示例 3

```text
输入：prices=[2]
输出：0
```

## 输入输出契约

- 核心代码模式：`def maxProfit(prices: List[int]) -> int`

- 参数含义：

  | 参数 | 类型 | 说明 |
  |---|---|---|
  | `prices` | `int[]` | 每日价格数组 |

- 返回值/原地修改：返回 `int`：最大利润。

### ACM 模式

```text
输入：
第一行一个整数 n，表示天数。
第二行 n 个整数，表示每天的价格。
输出：
输出能获取的最大利润，无法获利时输出 0，末尾换行。
```

- 对应文件：`solution_acm.py`（参考实现）、`starter_acm.py`（空白模板）；ACM 用例见 `tests.json` 的 `acm` 字段。

## 数据范围

- 以原题为准（源数据未给出具体数据范围，不在此编造上界）。
