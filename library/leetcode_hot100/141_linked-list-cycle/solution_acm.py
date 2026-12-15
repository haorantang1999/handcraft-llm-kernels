import sys

class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next

def main():
    # ① 算法核心思路：按输入构建链表并按 pos 连成环，再用快慢指针判断是否存在环
    # ② 关键步骤与易错点：pos 为 -1 或越界时不连环；建环通过 cur.next = nodes[pos] 指向入口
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
    has = False
    while fast and fast.next:
        slow = slow.next
        fast = fast.next.next
        if slow is fast:
            has = True
            break
    print('true' if has else 'false')

if __name__ == '__main__':
    main()
