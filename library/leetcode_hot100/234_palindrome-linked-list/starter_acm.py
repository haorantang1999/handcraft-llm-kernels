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
    vals = list(map(int, data[1:1 + n]))
    head = cur = ListNode()
    for v in vals:
        cur.next = ListNode(v)
        cur = cur.next
    head = head.next
    # TODO: 判断是否为回文链表，输出 true 或 false

if __name__ == '__main__':
    main()
