import sys

class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next

def main():
    # ① 算法核心思路：建链后按 pos 连环，快慢指针相遇后用双指针同步走找环入口
    # ② 关键步骤与易错点：entry 初始为 -1，无环时直接输出 -1；有环时输出入口节点的值
    # ③ 时间复杂度 O(n)，空间复杂度 O(n)（nodes 保存节点引用）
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
    slow = fast = head
    entry = -1
    while fast and fast.next:
        slow = slow.next
        fast = fast.next.next
        if slow is fast:
            p = head
            while p is not slow:
                p = p.next
                slow = slow.next
            entry = p.val
            break
    print(entry)

if __name__ == '__main__':
    main()
