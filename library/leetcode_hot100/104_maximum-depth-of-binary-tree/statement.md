# 104. 二叉树的最大深度

> 难度：Easy · 专题：二叉树 · Hot 100 出现频率：#72 · [LeetCode 原题](https://leetcode.cn/problems/maximum-depth-of-binary-tree/)

## 题目描述

给定一个二叉树 root，返回其最大深度。二叉树的最大深度是指从根节点到最远叶子节点的最长路径上的节点数。

## 示例

### 示例 1

```text
输入：root=[3, 9, 20, null, null, 15, 7]
输出：3
```

### 示例 2

```text
输入：root=[1, null, 2]
输出：2
```

### 示例 3

```text
输入：root=[1]
输出：1
```

## 输入输出契约

- 核心代码模式：`def maxDepth(root: TreeNode) -> int`

- 参数含义：

  | 参数 | 类型 | 说明 |
  |---|---|---|
  | `root` | `tree` | 二叉树根节点 |

- 返回值/原地修改：返回 `int`：二叉树的最大深度。

### ACM 模式

```text
输入：
第一行一个整数 n，表示节点个数。
第二行按层序给出 n 个节点值，用 null 表示空节点。
输出：
输出二叉树的最大深度（一个整数），末尾换行。树为空时输出 0。
```

- 对应文件：`solution_acm.py`（参考实现）、`starter_acm.py`（空白模板）；ACM 用例见 `tests.json` 的 `acm` 字段。

## 数据范围

- 以原题为准（源数据未给出具体数据范围，不在此编造上界）。
