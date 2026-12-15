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
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n1 = int(data[0])
    vals1 = list(map(int, data[1:1 + n1]))
    n2 = int(data[1 + n1])
    vals2 = list(map(int, data[2 + n1:2 + n1 + n2]))
    l1 = build(vals1)
    l2 = build(vals2)
    # TODO: 合并两个有序链表，输出合并后的节点值（空格分隔，末尾换行）

if __name__ == '__main__':
    main()
