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

# 思路：链表归并排序，快慢指针找中点把链表一分为二，递归排序后合并两条有序链。
# 关键点：快指针从 head.next 起步，保证偶数长度时 slow 落在左半段末尾。
# 易错点：拆链前先记录 mid，再把 slow.next 置空截断；合并用哑结点统一处理。
# 复杂度：时间 O(n log n)，空间 O(log n)（递归栈）。
def sortList(head):
    if not head or not head.next:
        return head
    slow, fast = head, head.next
    while fast and fast.next:
        slow = slow.next
        fast = fast.next.next
    mid = slow.next
    slow.next = None
    left = sortList(head)
    right = sortList(mid)
    dummy = ListNode(0)
    cur = dummy
    while left and right:
        if left.val <= right.val:
            cur.next = left
            left = left.next
        else:
            cur.next = right
            right = right.next
        cur = cur.next
    cur.next = left if left else right
    return dummy.next

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        print()
        return
    n = int(data[0])
    vals = list(map(int, data[1:1 + n]))
    res = sortList(build(vals))
    out = []
    while res:
        out.append(str(res.val))
        res = res.next
    print(' '.join(out))

if __name__ == "__main__":
    main()
