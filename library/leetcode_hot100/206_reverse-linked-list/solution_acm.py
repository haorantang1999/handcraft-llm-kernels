import sys

class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next

def main():
    # ① 算法核心思路：三指针迭代反转链表，逐个把 next 指向前驱节点
    # ② 关键步骤与易错点：先读 n 再读 n 个节点值；反转完成后从新表头 prev 开始顺序输出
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
    prev = None
    while head:
        nxt = head.next
        head.next = prev
        prev = head
        head = nxt
    out = []
    while prev:
        out.append(str(prev.val))
        prev = prev.next
    print(' '.join(out))

if __name__ == '__main__':
    main()
