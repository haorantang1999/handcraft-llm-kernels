# 141. 环形链表

> 难度：Easy · 专题：链表 · Hot 100 出现频率：#26 · [LeetCode 原题](https://leetcode.cn/problems/linked-list-cycle/)

## 题目描述

给你一个链表的头节点 head，判断链表中是否有环。如果链表中有某个节点可以通过连续跟踪 next 指针再次到达，则链表中存在环。若存在环返回 true，否则返回 false。使用快慢双指针可以在 O(1) 额外空间内完成判断。

> 本地题库说明：输入通过 `cycleList:[[节点值...], pos]` 构造，`pos` 为环入口下标（`-1` 表示无环）；参考实现与模板中的 `head` 是 `ListNode`。

## 示例

### 示例 1

```text
输入：head=[3, 2, 0, -4]（环入口下标 pos=1）
输出：true
```

### 示例 2

```text
输入：head=[1, 2]（环入口下标 pos=0）
输出：true
```

### 示例 3

```text
输入：head=[1]（环入口下标 pos=-1）
输出：false
```

## 输入输出契约

- 核心代码模式：`def hasCycle(head: ListNode) -> bool`

- 参数含义：

  | 参数 | 类型 | 说明 |
  |---|---|---|
  | `head` | `list` | 链表头节点（可能带环） |

- 返回值/原地修改：返回 `bool`：是否存在环。
- 评测输入：`head` 由 `cycleList:[[...], pos]` 构造，允许带环；`pos = -1` 表示无环。

### ACM 模式

```text
输入：
第一行两个整数 n 和 pos，n 表示链表长度，pos 表示环入口节点下标（-1 表示无环）。
第二行 n 个整数，表示链表节点值（从头到尾）。
输出：
若链表存在环，输出 true；否则输出 false。末尾换行。
```

- 对应文件：`solution_acm.py`（参考实现）、`starter_acm.py`（空白模板）；ACM 用例见 `tests.json` 的 `acm` 字段。

## 数据范围

- 以原题为准（源数据未给出具体数据范围，不在此编造上界）。
