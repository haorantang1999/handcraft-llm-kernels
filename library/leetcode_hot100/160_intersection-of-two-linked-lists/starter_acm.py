import sys

class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    lenA = int(data[0])
    lenB = int(data[1])
    valsA = list(map(int, data[2:2 + lenA]))
    valsB = list(map(int, data[2 + lenA:2 + lenA + lenB]))
    skipA = int(data[2 + lenA + lenB])
    skipB = int(data[3 + lenA + lenB])
    # TODO: 构建相交链表，输出相交点起的节点值（空格分隔，末尾换行）

if __name__ == '__main__':
    main()
