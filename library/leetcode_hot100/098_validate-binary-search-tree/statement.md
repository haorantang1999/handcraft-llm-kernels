# 98. 验证二叉搜索树

> 难度：Medium · 专题：二叉树 · Hot 100 出现频率：#82 · [LeetCode 原题](https://leetcode.cn/problems/validate-binary-search-tree/)

## 题目描述

给你一个二叉树的根节点 root，判断其是否是一个有效的二叉搜索树。有效二叉搜索树的定义为：节点的左子树只包含小于当前节点的数，节点的右子树只包含大于当前节点的数，并且左右子树本身也必须是二叉搜索树。

## 示例

### 示例 1

```text
输入：root=[2, 1, 3]
输出：true
```

### 示例 2

```text
输入：root=[5, 1, 4, null, null, 3, 6]
输出：false
```

### 示例 3

```text
输入：root=[1]
输出：true
```

## 输入输出契约

- 核心代码模式：`def isValidBST(root: TreeNode) -> bool`

- 参数含义：

  | 参数 | 类型 | 说明 |
  |---|---|---|
  | `root` | `tree` | 二叉树根节点 |

- 返回值/原地修改：返回 `bool`：是否为有效的二叉搜索树。

### ACM 模式

```text
输入：
第一行一个整数 n，表示节点个数。
第二行按层序给出 n 个节点值，用 null 表示空节点；n 为 0 时表示空树，第二行省略。
输出：
输出 true 或 false，表示该树是否为有效的二叉搜索树，末尾换行。
```

- 对应文件：`solution_acm.py`（参考实现）、`starter_acm.py`（空白模板）；ACM 用例见 `tests.json` 的 `acm` 字段。

## 数据范围

- 以原题为准（源数据未给出具体数据范围，不在此编造上界）。
