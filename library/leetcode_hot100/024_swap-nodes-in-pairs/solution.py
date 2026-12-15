# ListNode 由评测环境提供，请勿重复定义
def swapPairs(head):
    # ① 算法核心思路：哑节点加三指针，每轮交换相邻两个节点后前移到下一对
    # ② 关键步骤与易错点：先保存 a、b 再调整指向，顺序为 a.next = b.next、b.next = a、prev.next = b
    # ③ 时间复杂度 O(n)，空间复杂度 O(1)
    # 哑节点 + 三指针：prev -> a -> b，交换 a、b 后移动 prev
    dummy = ListNode(0)
    dummy.next = head
    prev = dummy
    while prev.next and prev.next.next:
        a = prev.next
        b = a.next
        a.next = b.next
        b.next = a
        prev.next = b
        prev = a
    return dummy.next
