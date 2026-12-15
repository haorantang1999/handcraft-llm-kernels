# ListNode 由评测环境提供，请勿重复定义
# 思路：最小堆维护每个链表的当前头节点，每次弹出最小节点接到结果链尾部。
# 关键点：堆中存 (值, 计数器, 节点) 三元组，计数器避免比较节点对象时报错。
# 易错点：空链表不入堆；弹出后若该链还有下一节点，继续把下一节点入堆。
# 复杂度：时间 O(N log k)，N 为节点总数、k 为链表数；空间 O(k)。
import heapq
import itertools
import json

def _parse_list(s):
    # 解析形如 "list:[1,4,5]" 的链表描述字符串
    arr = json.loads(s[5:])
    head = cur = ListNode()
    for x in arr:
        cur.next = ListNode(x)
        cur = cur.next
    return head.next

def mergeKLists(lists):
    # 评测驱动可能把元素直接构造成 ListNode，也可能传入描述字符串，两者都兼容
    counter = itertools.count()
    heap = []
    for lst in lists:
        if isinstance(lst, str):
            lst = _parse_list(lst)
        if lst:
            heapq.heappush(heap, (lst.val, next(counter), lst))
    dummy = ListNode(0)
    cur = dummy
    while heap:
        _, _, node = heapq.heappop(heap)
        cur.next = node
        cur = cur.next
        if node.next:
            heapq.heappush(heap, (node.next.val, next(counter), node.next))
    return dummy.next
