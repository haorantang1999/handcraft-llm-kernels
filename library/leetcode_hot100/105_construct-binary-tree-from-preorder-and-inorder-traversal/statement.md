# 105. 从前序与中序遍历序列构造二叉树

> 难度：Medium · 专题：二叉树 · Hot 100 出现频率：#56 · [LeetCode 原题](https://leetcode.cn/problems/construct-binary-tree-from-preorder-and-inorder-traversal/)

## 题目描述

给定两个整数数组 preorder 和 inorder，其中 preorder 是某二叉树的先序遍历结果，inorder 是同一棵树的中序遍历结果，请构造这棵二叉树并返回其根节点。题目保证两个数组中都不含重复数字。

## 示例

### 示例 1

```text
输入：preorder=[3, 9, 20, 15, 7], inorder=[9, 3, 15, 20, 7]
输出：[3, 9, 20, null, null, 15, 7]
```

### 示例 2

```text
输入：preorder=[1], inorder=[1]
输出：[1]
```

### 示例 3

```text
输入：preorder=[], inorder=[]
输出：[]
```

## 输入输出契约

- 核心代码模式：`def buildTree(preorder: List[int], inorder: List[int]) -> TreeNode`

- 参数含义：

  | 参数 | 类型 | 说明 |
  |---|---|---|
  | `preorder` | `int[]` | 前序遍历序列 |
  | `inorder` | `int[]` | 中序遍历序列 |

- 返回值/原地修改：返回 `tree`：构造出的二叉树根节点。

### ACM 模式

```text
输入：
第一行一个整数 n，表示节点个数。
第二行 n 个整数，表示前序遍历 preorder。
第三行 n 个整数，表示中序遍历 inorder。
n 为 0 时后两行省略。
输出：
输出构造出的二叉树的层序表示：节点值用空格分隔，null 表示空子节点（末尾多余的 null 省略），末尾换行；树为空时输出空行。
```

- 对应文件：`solution_acm.py`（参考实现）、`starter_acm.py`（空白模板）；ACM 用例见 `tests.json` 的 `acm` 字段。

## 数据范围

- 以原题为准（源数据未给出具体数据范围，不在此编造上界）。
