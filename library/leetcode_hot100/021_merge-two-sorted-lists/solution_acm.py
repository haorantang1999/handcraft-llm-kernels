import sys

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

def main():
    # ① 算法核心思路：归并两个有序链表，每次取较小节点接到哑节点之后
    # ② 关键步骤与易错点：先读 n1、vals1 再读 n2、vals2；剩余链整体接入后顺序输出
    # ③ 时间复杂度 O(n1 + n2)，空间复杂度 O(n1 + n2)（构建链表）
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n1 = int(data[0])
    vals1 = list(map(int, data[1:1 + n1]))
    n2 = int(data[1 + n1])
    vals2 = list(map(int, data[2 + n1:2 + n1 + n2]))
    l1 = build(vals1)
    l2 = build(vals2)
    dummy = ListNode(0)
    cur = dummy
    while l1 and l2:
        if l1.val <= l2.val:
            cur.next = l1
            l1 = l1.next
        else:
            cur.next = l2
            l2 = l2.next
        cur = cur.next
    cur.next = l1 if l1 else l2
    out = []
    p = dummy.next
    while p:
        out.append(str(p.val))
        p = p.next
    print(' '.join(out))

if __name__ == '__main__':
    main()
