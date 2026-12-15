# 234. 回文链表

> 难度：Easy · 专题：链表 · Hot 100 出现频率：#75 · [LeetCode 原题](https://leetcode.cn/problems/palindrome-linked-list/)

## 题目描述

给你一个单链表的头节点 head，请你判断该链表是否为回文链表。如果是回文链表返回 true，否则返回 false。可以使用快慢指针找到链表中点，反转后半部分后与前半部分逐节点比较，额外空间复杂度为 O(1)。

## 示例

### 示例 1

```text
输入：head=[1, 2, 2, 1]
输出：true
```

### 示例 2

```text
输入：head=[1, 2]
输出：false
```

### 示例 3

```text
输入：head=[1]
输出：true
```

## 输入输出契约

- 核心代码模式：`def isPalindrome(head: ListNode) -> bool`

- 参数含义：

  | 参数 | 类型 | 说明 |
  |---|---|---|
  | `head` | `list` | 链表头节点 |

- 返回值/原地修改：返回 `bool`：是否为回文链表。

### ACM 模式

```text
输入：
第一行一个整数 n，表示链表长度。
第二行 n 个整数，表示链表节点值（从头到尾）。
输出：
若链表是回文链表，输出 true；否则输出 false。末尾换行。
```

- 对应文件：`solution_acm.py`（参考实现）、`starter_acm.py`（空白模板）；ACM 用例见 `tests.json` 的 `acm` 字段。

## 数据范围

- 以原题为准（源数据未给出具体数据范围，不在此编造上界）。
