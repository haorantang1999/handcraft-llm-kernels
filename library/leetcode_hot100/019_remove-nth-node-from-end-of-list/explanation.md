# 删除链表的倒数第 N 个结点 · 题解精讲

## 一句话思路

用哑节点 `dummy` 指向 `head`，快指针 `fast` 从 `dummy` 先走 `n` 步，然后快慢指针 `fast`、`slow` 同步前进；当 `fast` 到达最后一个节点（`fast.next` 为空）时，`slow` 恰好停在待删节点的前驱，执行 `slow.next = slow.next.next` 即可。

## 从暴力到最优

最直接的做法是两次遍历：第一次数出链表长度 `L`，第二次走到第 `L - n` 个节点（从 0 开始编号）执行删除。时间 $O(L)$、空间 $O(1)$，但需要遍历两遍；题目常追问「能否只遍历一次」。

一次遍历的关键是**让两个指针保持固定间距**。让 `fast` 领先 `slow` 恰好 `n` 个节点：当 `fast` 走到最后一个节点时，`slow` 与 `fast` 之间隔着 `n` 个节点，从 `slow` 再走 `n` 步到达 `fast`，说明 `slow` 后面正好有 `n` 个节点（含 `fast`），所以 `slow` 就是倒数第 `n` 个节点的前驱。这样只走一遍，且不需要预先知道长度。

删除头节点是最容易出错的边界。引入哑节点 `dummy`（`dummy.next = head`），让「待删节点是头节点」与「待删节点在中间」走同一套逻辑：`slow` 从 `dummy` 出发，即使删除的是头节点，`slow` 也是 `dummy`，`slow.next = slow.next.next` 直接改掉 `dummy.next`，最后返回 `dummy.next`。

## 关键步骤（对照参考代码）

1. 入口 `def removeNthFromEnd(head, n)`。`dummy = ListNode(0)`、`dummy.next = head`。
2. `fast = slow = dummy`：两个指针都从哑节点出发。
3. `for _ in range(n): fast = fast.next`：让 `fast` 先走 `n` 步。因为题目保证 $1 \le n \le$ 链表长度，这一步不会走到 `None`。
4. `while fast.next:`：同步前进 `fast = fast.next; slow = slow.next`。循环在 `fast` 到达最后一个节点时停止，此时 `slow` 位于待删节点的前驱。
5. `slow.next = slow.next.next`：跳过待删节点。
6. `return dummy.next`：返回真正的头节点。若删的是头节点，`dummy.next` 已经变成第二个节点；若删完为空，`dummy.next` 为 `None`，序列化为空链表。

## 边界与易错点

- **删除头节点**：`head = [1], n = 1`。`fast` 从 `dummy` 走 1 步到节点 1；`fast.next` 为 `None`，循环不执行；`slow` 仍是 `dummy`；`slow.next = slow.next.next` 使 `dummy.next = None`；返回 `None`（`list:[]`）。若没有哑节点，需要单独判断 `n == 链表长度` 并返回 `head.next`，容易漏。
- **删除尾节点**：`head = [1, 2], n = 1`。`fast` 走 1 步到节点 1；`while fast.next` 执行一次：`fast` 到节点 2、`slow` 到节点 1；循环结束；`slow.next = None`，返回 `[1]`。删除尾节点不需要特殊处理。
- **n 等于链表长度**：`[1, 2], n = 2`。`fast` 走 2 步到节点 2；`fast.next` 为空，循环不执行；`slow = dummy`；删掉 `dummy.next`，返回 `[2]`。这验证了 `dummy` 的作用。
- **循环条件用 `while fast.next` 而不是 `while fast`**：`fast` 先走 `n` 步后若停在最后一个节点，用 `while fast` 会再走一步到 `None`，`slow` 会停在待删节点本身而不是前驱，必须再维护 `prev` 才能删除。用 `fast.next` 恰好停在最后一个节点，`slow` 是前驱。
- **空链表 / n 非法**：题目保证 $1 \le n \le$ 链表长度，因此空链表或 `n` 超过长度不会出现；但参考解没有防御：若 `head = None` 且 `n >= 1`，`fast = fast.next` 会把 `fast` 变成 `None`，随后 `fast.next` 抛 `AttributeError`。工程代码应先校验。
- **`n = 0`**：题目不出现；若传入 `n = 0`，`for` 不执行，`while fast.next` 会一路走到尾，`slow` 停在倒数第一个节点，结果删掉尾节点，语义错误，需要提前特判。
- **原地修改与返回**：参考解直接改 `slow.next`，复用输入节点，不新建节点（`dummy` 除外）；调用后原链表结构被修改。返回值必须是 `dummy.next` 而不是 `head`，因为 `head` 可能已被删除。

## 复杂度分析

- 时间：$O(L)$，$L$ 为链表长度。`fast` 先走 $n$ 步，再与 `slow` 同步走 $L - n$ 步，合计 $L$ 步；每一步 $O(1)$。
- 空间：$O(1)$。只用了 `dummy`、`fast`、`slow`、循环变量等常数个节点/指针，没有递归栈，也没有新建链表。若用递归到链表末尾再回溯计数，递归栈会占 $O(L)$，这是递归写法与迭代写法的空间差异。

## 面试追问

- **问**：没有哑节点时删除头节点要怎么处理？为什么哑节点更稳？
  **答**：没有哑节点时，`slow` 从 `head` 出发，若删除的正是头节点（`n == L`），`slow` 无法停在「头节点的前驱」，只能单独判断并返回 `head.next`；而删除中间/尾节点又走另一套逻辑。加一个 `dummy` 后，所有节点（包括原来的头）都有前驱，删除逻辑统一成 `slow.next = slow.next.next`，最后返回 `dummy.next`。代价是多一个节点，`O(1)` 空间。

- **问**：为什么循环条件用 `while fast.next` 而不是 `while fast`？用 `[1,2,3,4,5], n=2` 推演会有什么不同？
  **答**：`dummy` 出发，`fast` 先走 2 步到节点 2。用 `while fast.next`：`fast` 依次到 3、4、5，同时 `slow` 从 `dummy` 到 1、2、3；当 `fast` 在 5 时 `fast.next` 为空，循环停止，`slow` 在 3，正好是待删节点 4 的前驱，`slow.next = slow.next.next` 删掉 4。若用 `while fast`：`fast` 会从 5 再走到 `None`，`slow` 同步走到 4（待删节点本身），此时需要额外的 `prev` 才能删除，或者会删错节点。

- **问**：如果要求用递归或两次遍历实现，分别怎么写？复杂度如何？
  **答**：两次遍历：先走一遍求长度 `L`，再从 `dummy` 走 `L - n` 步到待删节点前驱，删除后返回 `dummy.next`；时间 $O(L)$、空间 $O(1)$，但要遍历两遍，不符合「一次遍历」的追问要求。递归：先递归到链表尾部，回溯时用计数器 `cnt`，当 `cnt == n` 时返回 `node.next` 跳过当前节点，否则返回 `node`；时间 $O(L)$，递归栈 $O(L)$。递归写起来短，但长链表有栈溢出风险；迭代快慢指针是两者中空间最优的。

- **问**：如果 `n` 可能为 0 或大于链表长度，应该怎么处理？返回被删节点的值又该怎么改？
  **答**：先求长度或先校验：`n <= 0` 直接返回 `head`；`n > L` 也返回 `head`（或按题目约定忽略）；空链表直接返回 `None`。也可以在快指针先走时检查 `fast is None`，若提前为空说明 `n` 超长，直接返回 `head`。要返回值：在 `slow.next = slow.next.next` 之前先保存 `removed = slow.next.val`，删除后再返回 `removed`；若要返回被删节点本身，注意它的 `next` 仍指向后继，若要求「摘除」可先 `removed.next = None`。

## 关联题目与模板

- 关联：LC021 合并两个有序链表、LC024 两两交换链表中的节点、LC025 K 个一组翻转链表（都是哑节点 + 指针重连）；LC206 反转链表（三指针）；LC876 链表的中间结点（快慢指针）；LC141 环形链表（快慢指针相遇）。
- 模板：**快慢指针（固定间距）+ 哑节点**。链表题里「倒数第 k 个」「中间节点」「是否有环」都能用快慢指针；「删除/插入可能发生在头节点」时优先加 `dummy`。写指针题时先画图确认每个指针停在哪里，再决定循环条件是 `while fast` 还是 `while fast.next`。
