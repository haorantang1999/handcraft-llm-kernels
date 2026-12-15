# ListNode 由评测环境提供，请勿重复定义
def removeNthFromEnd(head, n):
    # ① 算法核心思路：快指针先走 n 步，再与慢指针同步前进，使慢指针停在待删节点的前驱
    # ② 关键步骤与易错点：哑节点统一处理删除头节点的情况；删除操作为 slow.next = slow.next.next
    # ③ 时间复杂度 O(n)，空间复杂度 O(1)
    # 快指针先走 n 步，随后快慢指针同步前进，慢指针停在待删节点的前驱
    dummy = ListNode(0)
    dummy.next = head
    fast = slow = dummy
    for _ in range(n):
        fast = fast.next
    while fast.next:
        fast = fast.next
        slow = slow.next
    slow.next = slow.next.next
    return dummy.next
