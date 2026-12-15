# ListNode 由评测环境提供，请勿重复定义
# 思路：按 k 个节点为一组，借助哑结点和区间反转 [a, b) 实现整组翻转后重新拼接。
# 关键点：先检查剩余节点是否满 k 个，不足则保持原序直接返回。
# 易错点：反转后要用 first 接上下一段的头 nxt，并让 pre 前进到 first 作为下一组前驱。
# 复杂度：时间 O(n)，空间 O(1)。
def reverseKGroup(head, k):
    # 反转区间 [a, b)，返回新头
    def rev(a, b):
        pre = None
        while a != b:
            nxt = a.next
            a.next = pre
            pre = a
            a = nxt
        return pre

    dummy = ListNode(0)
    dummy.next = head
    pre = dummy
    while True:
        tail = pre
        for _ in range(k):
            tail = tail.next
            if tail is None:
                return dummy.next  # 剩余不足 k 个，保持原序
        nxt = tail.next
        first = pre.next
        pre.next = rev(first, tail.next)
        first.next = nxt
        pre = first
