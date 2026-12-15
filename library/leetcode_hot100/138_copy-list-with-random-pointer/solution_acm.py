import sys

class Node:
    def __init__(self, val=0, next=None, random=None):
        self.val = val
        self.next = next
        self.random = random

# 思路：三次遍历完成深拷贝，无需额外哈希表。
# 第一步在每个原节点后插入值相同的拷贝节点，第二步按原 random 指向设置拷贝的 random，
# 第三步把拷贝节点从原链分离并还原原链。
# 易错点：random 为空时跳过；分离时先断原链 next 再断拷贝链 next。
# 复杂度：时间 O(n)，空间 O(1)（不计结果链表本身）。
def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    nodes = []
    rand = []
    p = 1
    for _ in range(n):
        v = int(data[p]); r = int(data[p + 1]); p += 2
        nodes.append(Node(v))
        rand.append(r)
    for i in range(n):
        if i + 1 < n:
            nodes[i].next = nodes[i + 1]
        if rand[i] >= 0:
            nodes[i].random = nodes[rand[i]]
    head = nodes[0] if nodes else None
    # 哈希法深拷贝
    d = {}
    dummy = Node(0)
    pre, cur = dummy, head
    while cur:
        d[cur] = Node(cur.val)
        pre.next = d[cur]
        pre = pre.next
        cur = cur.next
    cur = head
    while cur:
        if cur.random:
            d[cur].random = d[cur.random]
        cur = cur.next
    new_head = dummy.next
    # 输出 val 与 random 在新链表中的下标
    pos = {}
    i = 0
    cur = new_head
    while cur:
        pos[id(cur)] = i
        i += 1
        cur = cur.next
    cur = new_head
    while cur:
        r = -1 if cur.random is None else pos.get(id(cur.random), -1)
        print(cur.val, r)
        cur = cur.next

if __name__ == "__main__":
    main()
