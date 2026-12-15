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
    # ① 算法核心思路：从最低位逐位相加并进位，生成结果链表后顺序输出
    # ② 关键步骤与易错点：先读 n1、vals1 再读 n2、vals2；循环条件包含 carry 以处理最后进位
    # ③ 时间复杂度 O(max(n1, n2))，空间复杂度 O(max(n1, n2))（结果链）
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
    out = []
    p = dummy.next
    while p:
        out.append(str(p.val))
        p = p.next
    print(' '.join(out))

if __name__ == '__main__':
    main()
