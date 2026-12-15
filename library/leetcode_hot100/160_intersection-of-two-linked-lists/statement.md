# 160. 相交链表

> 难度：Easy · 专题：链表 · Hot 100 出现频率：#30 · [LeetCode 原题](https://leetcode.cn/problems/intersection-of-two-linked-lists/)

## 题目描述

给你两个单链表的头节点 headA 和 headB，请你找出并返回两个单链表相交的起始节点。题目保证两条链表确实相交。可以使用双指针法：两个指针各自遍历完所在链表后换到另一条链表继续走，最终会在相交点相遇，额外空间复杂度为 O(1)。

> 本地题库说明：输入通过 `intersectList:[[listA], [listB], skipA, skipB]` 构造，两条链表在指定下标起共享同一段节点；返回相交起始节点（`ListNode`），评测按该节点起的值序列比较。

## 示例

### 示例 1

```text
输入：headA=[4, 1, 8, 4, 5], headB=[5, 0, 1, 8, 4, 5], skipA=2, skipB=3
输出：[8, 4, 5]
```

### 示例 2

```text
输入：headA=[1, 2, 3], headB=[9, 2, 3], skipA=1, skipB=1
输出：[2, 3]
```

### 示例 3

```text
输入：headA=[1], headB=[1], skipA=0, skipB=0
输出：[1]
```

## 输入输出契约

- 核心代码模式：`def getIntersectionNode(headA: ListNode, headB: ListNode) -> ListNode`

- 参数含义：

  | 参数 | 类型 | 说明 |
  |---|---|---|
  | `headA` | `list` | 链表 A 的头节点 |
  | `headB` | `list` | 链表 B 的头节点 |

- 返回值/原地修改：返回 `list`：相交起始节点（无相交返回 null）。
- 评测输入：`headA` 由 `intersectList` 构造，`headB` 取共享尾部对应的 B 链头（`intersectB:`）。

### ACM 模式

```text
输入：
第一行两个整数 lenA 和 lenB，分别表示链表 A 和链表 B 的长度。
第二行 lenA 个整数，表示链表 A。
第三行 lenB 个整数，表示链表 B（其中与 A 共享的后缀段从 skipB 下标开始）。
第四行两个整数 skipA 和 skipB，表示 A 从下标 skipA 起、B 从下标 skipB 起共享同一段节点（保证两链确实相交）。
输出：
输出从相交点开始到链表末尾的节点值（从头到尾），空格分隔，末尾换行。
```

- 对应文件：`solution_acm.py`（参考实现）、`starter_acm.py`（空白模板）；ACM 用例见 `tests.json` 的 `acm` 字段。

## 数据范围

- 以原题为准（源数据未给出具体数据范围，不在此编造上界）。
