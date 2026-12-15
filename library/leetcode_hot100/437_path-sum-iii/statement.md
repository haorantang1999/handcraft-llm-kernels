# 437. 路径总和 III

> 难度：Medium · 专题：二叉树 · Hot 100 出现频率：#304 · [LeetCode 原题](https://leetcode.cn/problems/path-sum-iii/)

## 题目描述

给定一个二叉树的根节点 root 和一个整数 targetSum，求该二叉树中节点值之和等于 targetSum 的路径的数目。路径不需要从根节点开始，也不需要在叶子节点结束，但路径方向必须是向下的（只能从父节点走到子节点）。

## 示例

### 示例 1

```text
输入：root=[10, 5, -3, 3, 2, null, 11, 3, -2, null, 1], targetSum=8
输出：3
```

### 示例 2

```text
输入：root=[1], targetSum=1
输出：1
```

### 示例 3

```text
输入：root=[1], targetSum=0
输出：0
```

## 输入输出契约

- 核心代码模式：`def pathSum(root: TreeNode, targetSum: int) -> int`

- 参数含义：

  | 参数 | 类型 | 说明 |
  |---|---|---|
  | `root` | `tree` | 二叉树根节点 |
  | `targetSum` | `int` | 目标和 |

- 返回值/原地修改：返回 `int`：路径和等于 targetSum 的路径数目。

### ACM 模式

```text
输入：
第一行一个整数 n，表示节点个数。
第二行按层序给出 n 个节点值，用 null 表示空节点。
第三行一个整数 targetSum。
输出：
输出节点值之和等于 targetSum 的路径数目，末尾换行。
```

- 对应文件：`solution_acm.py`（参考实现）、`starter_acm.py`（空白模板）；ACM 用例见 `tests.json` 的 `acm` 字段。

## 数据范围

- 以原题为准（源数据未给出具体数据范围，不在此编造上界）。
