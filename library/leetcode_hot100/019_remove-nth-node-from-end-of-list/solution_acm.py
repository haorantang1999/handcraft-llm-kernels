import sys

class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next

def main():
    # ① 算法核心思路：快指针先走 N 步，再与慢指针同步前进，慢指针停在待删节点前驱后删除
    # ② 关键步骤与易错点：输入为 n 和 N 两个数，注意读取顺序；哑节点避免删除头节点时的特判
    # ③ 时间复杂度 O(n)，空间复杂度 O(n)（构建链表）
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    N = int(data[1])
    vals = list(map(int, data[2:2 + n]))
    head = cur = ListNode()
    for v in vals:
        cur.next = ListNode(v)
        cur = cur.next
    head = head.next
    dummy = ListNode(0, head)
    fast = slow = dummy
    for _ in range(N):
        fast = fast.next
    while fast.next:
        fast = fast.next
        slow = slow.next
    slow.next = slow.next.next
    out = []
    p = dummy.next
    while p:
        out.append(str(p.val))
        p = p.next
    print(' '.join(out))

if __name__ == '__main__':
    main()
