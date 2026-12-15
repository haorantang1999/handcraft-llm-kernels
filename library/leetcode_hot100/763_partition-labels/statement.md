# 763. 划分字母区间

> 难度：Medium · 专题：贪心 · Hot 100 出现频率：#215 · [LeetCode 原题](https://leetcode.cn/problems/partition-labels/)

## 题目描述

给定一个只含小写字母的字符串 s，把它划分为尽可能多的片段，使得同一字母最多出现在一个片段中。返回一个表示每个字符串片段长度的数组。

## 示例

### 示例 1

```text
输入：s="ababcbacadefegdehijhklij"
输出：[9, 7, 8]
```

### 示例 2

```text
输入：s="eccbbbbdec"
输出：[10]
```

### 示例 3

```text
输入：s="a"
输出：[1]
```

## 输入输出契约

- 核心代码模式：`def partitionLabels(s: str) -> List[int]`

- 参数含义：

  | 参数 | 类型 | 说明 |
  |---|---|---|
  | `s` | `string` | 小写字母字符串 |

- 返回值/原地修改：返回 `int[]`：各片段长度数组。

### ACM 模式

```text
输入：
第一行一个字符串 s，仅包含小写字母。
输出：
输出每个片段包含的字母个数，空格分隔，末尾换行。
```

- 对应文件：`solution_acm.py`（参考实现）、`starter_acm.py`（空白模板）；ACM 用例见 `tests.json` 的 `acm` 字段。

## 数据范围

- 以原题为准（源数据未给出具体数据范围，不在此编造上界）。
