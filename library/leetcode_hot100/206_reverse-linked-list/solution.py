# ListNode 由评测环境提供，请勿重复定义
def reverseList(head):
    # ① 算法核心思路：三指针 prev、cur、nxt 迭代，把每个节点的 next 指向前驱，实现整链反转
    # ② 关键步骤与易错点：先用 nxt 保存 cur.next 再修改指向，避免断链；结束时 prev 即新链表头
    # ③ 时间复杂度 O(n)，空间复杂度 O(1)
    # 三指针迭代：prev / cur / nxt，逐个反转 next 指向
    prev = None
    cur = head
    while cur:
        nxt = cur.next
        cur.next = prev
        prev = cur
        cur = nxt
    return prev
