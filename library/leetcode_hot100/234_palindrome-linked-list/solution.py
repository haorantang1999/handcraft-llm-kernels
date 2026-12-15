# ListNode 由评测环境提供，请勿重复定义
def isPalindrome(head):
    # ① 算法核心思路：快慢指针找中点，反转后半段链表，再从两端向中间逐节点比较值
    # ② 关键步骤与易错点：循环条件 fast and fast.next 保证奇偶长度均正确；只需比较后半段长度
    # ③ 时间复杂度 O(n)，空间复杂度 O(1)
    # 快慢指针找中点，反转后半段后逐节点比较
    slow = fast = head
    while fast and fast.next:
        slow = slow.next
        fast = fast.next.next
    prev = None
    while slow:
        nxt = slow.next
        slow.next = prev
        prev = slow
        slow = nxt
    left, right = head, prev
    while right:
        if left.val != right.val:
            return False
        left = left.next
        right = right.next
    return True
