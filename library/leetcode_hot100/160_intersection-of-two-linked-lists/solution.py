# ListNode 由评测环境提供，请勿重复定义
def getIntersectionNode(headA, headB):
    # ① 算法核心思路：双指针分别从 headA、headB 出发，走完本链后换到另一条链，消除长度差后在交点相遇
    # ② 关键步骤与易错点：用 pA.next if pA else headB 实现换链；若不相交，两指针最终同时为 None 退出循环
    # ③ 时间复杂度 O(lenA + lenB)，空间复杂度 O(1)
    # 双指针：各自走完本链后换到另一条链，最终在相交点相遇
    pA, pB = headA, headB
    while pA is not pB:
        pA = pA.next if pA else headB
        pB = pB.next if pB else headA
    return pA
