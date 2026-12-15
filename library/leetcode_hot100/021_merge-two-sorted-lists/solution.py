# ListNode 由评测环境提供，请勿重复定义
def mergeTwoLists(list1, list2):
    # ① 算法核心思路：哑节点加尾指针归并，每轮取两个链表当前节点中的较小者接到结果尾部
    # ② 关键步骤与易错点：比较用 <= 保持稳定性；循环结束后把剩余整段链直接接入
    # ③ 时间复杂度 O(n1 + n2)，空间复杂度 O(1)（不新建节点）
    # 归并：每次取较小节点接到结果链表尾部
    dummy = ListNode(0)
    cur = dummy
    while list1 and list2:
        if list1.val <= list2.val:
            cur.next = list1
            list1 = list1.next
        else:
            cur.next = list2
            list2 = list2.next
        cur = cur.next
    cur.next = list1 if list1 else list2
    return dummy.next
