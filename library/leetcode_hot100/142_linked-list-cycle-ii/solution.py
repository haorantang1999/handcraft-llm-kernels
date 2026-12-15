# ListNode 由评测环境提供，请勿重复定义
def detectCycle(head):
    # ① 算法核心思路：快慢指针先在环内相遇，再让指针从 head 与 slow 同步前进，交点即环入口
    # ② 关键步骤与易错点：相遇后 head 到入口的距离等于相遇点到入口的距离；无环时返回 -1
    # ③ 时间复杂度 O(n)，空间复杂度 O(1)
    # 快慢指针相遇后，从头再同步走，相遇点即环入口
    slow = fast = head
    while fast and fast.next:
        slow = slow.next
        fast = fast.next.next
        if slow is fast:
            p = head
            while p is not slow:
                p = p.next
                slow = slow.next
            return p.val
    return -1
