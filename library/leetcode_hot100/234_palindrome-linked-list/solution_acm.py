import sys

class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next

def main():
    # ① 算法核心思路：快慢指针定位中点，反转后半段后与前半段逐节点比较判回文
    # ② 关键步骤与易错点：比较循环以 right 非空为条件避免越界；结果输出 true 或 false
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
    slow = fast = head
    while fast and fast.next:
        slow = slow.next
        fast = fast.next.next
    prev = None
    while slow:
        nxt = slow.next
        slow.next = prev
        prev = slow
        slow = nxt
    left, right = head, prev
    ok = True
    while right:
        if left.val != right.val:
            ok = False
            break
        left = left.next
        right = right.next
    print('true' if ok else 'false')

if __name__ == '__main__':
    main()
