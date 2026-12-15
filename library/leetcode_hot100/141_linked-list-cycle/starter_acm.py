import sys

class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    pos = int(data[1])
    vals = list(map(int, data[2:2 + n]))
    head = cur = ListNode()
    nodes = []
    for v in vals:
        cur.next = ListNode(v)
        cur = cur.next
        nodes.append(cur)
    if nodes and 0 <= pos < n:
        cur.next = nodes[pos]
    head = head.next
    # TODO: 判断链表是否有环，输出 true 或 false

if __name__ == '__main__':
    main()
