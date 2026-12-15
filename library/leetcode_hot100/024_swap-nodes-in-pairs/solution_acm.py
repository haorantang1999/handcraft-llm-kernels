import sys

class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next

def main():
    # ① 算法核心思路：三指针每轮交换相邻两个节点，直到剩余不足两个节点
    # ② 关键步骤与易错点：交换顺序为先接 a 的后继，再让 b 指向 a，最后让 prev 指向 b
    # ③ 时间复杂度 O(n)，空间复杂度 O(n)（构建链表）
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    vals = list(map(int, data[1:1 + n]))
    head = cur = ListNode()
    for v in vals:
        cur.next = ListNode(v)
        cur = cur.next
    head = head.next
    dummy = ListNode(0, head)
    prev = dummy
    while prev.next and prev.next.next:
        a = prev.next
        b = a.next
        a.next = b.next
        b.next = a
        prev.next = b
        prev = a
    out = []
    p = dummy.next
    while p:
        out.append(str(p.val))
        p = p.next
    print(' '.join(out))

if __name__ == '__main__':
    main()
