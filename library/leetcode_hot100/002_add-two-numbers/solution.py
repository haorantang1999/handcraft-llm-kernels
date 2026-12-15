# ListNode 由评测环境提供，请勿重复定义
def addTwoNumbers(l1, l2):
    # ① 算法核心思路：从最低位起逐位相加并记录进位，结果链按位生成新节点
    # ② 关键步骤与易错点：循环条件 l1 or l2 or carry 覆盖两链表不等长和最高位进位两种场景
    # ③ 时间复杂度 O(max(n1, n2))，空间复杂度 O(max(n1, n2))（结果链）
    # 逐位相加并处理进位，最高位进位需新增节点
    dummy = ListNode(0)
    cur = dummy
    carry = 0
    while l1 or l2 or carry:
        s = carry
        if l1:
            s += l1.val
            l1 = l1.next
        if l2:
            s += l2.val
            l2 = l2.next
        cur.next = ListNode(s % 10)
        cur = cur.next
        carry = s // 10
    return dummy.next
