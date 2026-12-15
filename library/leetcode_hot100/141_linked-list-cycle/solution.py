# ListNode 由评测环境提供，请勿重复定义
def hasCycle(head):
    # ① 算法核心思路：快慢指针从 head 出发，快指针每次走两步，若有环两者必在环内相遇
    # ② 关键步骤与易错点：循环条件 fast and fast.next 防止快指针越界；用 is 判断是否为同一节点
    # ③ 时间复杂度 O(n)，空间复杂度 O(1)
    # 快慢指针：快指针每次走两步，若相遇则存在环
    slow = fast = head
    while fast and fast.next:
        slow = slow.next
        fast = fast.next.next
        if slow is fast:
            return True
    return False
