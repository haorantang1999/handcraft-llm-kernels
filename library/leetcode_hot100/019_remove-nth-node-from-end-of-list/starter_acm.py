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
    N = int(data[1])
    vals = list(map(int, data[2:2 + n]))
    head = cur = ListNode()
    for v in vals:
        cur.next = ListNode(v)
        cur = cur.next
    head = head.next
    # TODO: 删除倒数第 N 个节点，输出剩余节点值（空格分隔，末尾换行）

if __name__ == '__main__':
    main()
