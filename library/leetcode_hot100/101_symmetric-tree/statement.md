# 101. 对称二叉树

> 难度：Easy · 专题：二叉树 · Hot 100 出现频率：#65 · [LeetCode 原题](https://leetcode.cn/problems/symmetric-tree/)

## 题目描述

给你一个二叉树的根节点 root，检查它是否轴对称。一棵二叉树是轴对称的，当且仅当它的左右子树互为镜像。

## 示例

### 示例 1

```text
输入：root=[1, 2, 2, 3, 4, 4, 3]
输出：true
```

### 示例 2

```text
输入：root=[1, 2, 2, null, 3, null, 3]
输出：false
```

### 示例 3

```text
输入：root=[1, 2, 2]
输出：true
```

## 输入输出契约

- 核心代码模式：`def isSymmetric(root: TreeNode) -> bool`

- 参数含义：

  | 参数 | 类型 | 说明 |
  |---|---|---|
  | `root` | `tree` | 二叉树根节点 |

- 返回值/原地修改：返回 `bool`：是否轴对称。

### ACM 模式

```text
输入：
第一行一个整数 n，表示节点个数。
第二行按层序给出 n 个节点值，用 null 表示空节点。
输出：
输出 true 或 false，表示该二叉树是否轴对称，末尾换行。
```

- 对应文件：`solution_acm.py`（参考实现）、`starter_acm.py`（空白模板）；ACM 用例见 `tests.json` 的 `acm` 字段。

## 数据范围

- 以原题为准（源数据未给出具体数据范围，不在此编造上界）。
