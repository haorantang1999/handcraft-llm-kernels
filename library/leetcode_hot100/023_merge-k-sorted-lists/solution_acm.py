import sys
import heapq
import itertools

class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next

def build(vals):
    head = cur = ListNode()
    for v in vals:
        cur.next = ListNode(v)
        cur = cur.next
    return head.next

# 思路：最小堆维护每个链表的当前头节点，每次弹出最小节点接到结果链尾部。
# 关键点：堆中存 (值, 计数器, 节点) 三元组，计数器避免比较节点对象时报错。
# 易错点：空链表不入堆；弹出后若该链还有下一节点，继续把下一节点入堆。
# 复杂度：时间 O(N log k)，N 为节点总数、k 为链表数；空间 O(k)。
def main():
    data = sys.stdin.read().strip().split()
    if not data:
        print()
        return
    it = iter(data)
    k = int(next(it))
    lists = []
    for _ in range(k):
        n = int(next(it))
        vals = [int(next(it)) for _ in range(n)]
        lists.append(build(vals))
    # 最小堆：依次取出当前最小节点
    counter = itertools.count()
    heap = []
    for i, h in enumerate(lists):
        if h:
            heapq.heappush(heap, (h.val, next(counter), h))
    dummy = ListNode(0)
    cur = dummy
    while heap:
        _, _, node = heapq.heappop(heap)
        cur.next = node
        cur = cur.next
        if node.next:
            heapq.heappush(heap, (node.next.val, next(counter), node.next))
    out = []
    cur = dummy.next
    while cur:
        out.append(str(cur.val))
        cur = cur.next
    print(' '.join(out))

if __name__ == "__main__":
    main()
