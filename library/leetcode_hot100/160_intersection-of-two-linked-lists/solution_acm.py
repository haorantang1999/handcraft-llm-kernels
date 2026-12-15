import sys

class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next

def main():
    # ① 算法核心思路：A、B 共享一段尾部；双指针各自走完本链后换链，长度差消除后在交点相遇
    # ② 关键步骤与易错点：B 先建 skipB 个独立前缀节点，再接入 A 的 nodesA[skipA] 共享段；无交点时输出空行
    # ③ 时间复杂度 O(lenA + lenB)，空间复杂度 O(lenA)（nodesA 保存节点引用）
    data = sys.stdin.read().strip().split()
    if not data:
        return
    lenA = int(data[0])
    lenB = int(data[1])
    valsA = list(map(int, data[2:2 + lenA]))
    valsB = list(map(int, data[2 + lenA:2 + lenA + lenB]))
    skipA = int(data[2 + lenA + lenB])
    skipB = int(data[3 + lenA + lenB])
    # 构建链表 A
    headA = cur = ListNode()
    nodesA = []
    for v in valsA:
        cur.next = ListNode(v)
        cur = cur.next
        nodesA.append(cur)
    headA = headA.next
    # 构建链表 B：前缀为 valsB[:skipB]，随后接入 A 的共享段
    headB = cur = ListNode()
    for v in valsB[:skipB]:
        cur.next = ListNode(v)
        cur = cur.next
    if nodesA and 0 <= skipA < len(nodesA):
        cur.next = nodesA[skipA]
    headB = headB.next
    # 双指针找相交点
    pA, pB = headA, headB
    while pA is not pB:
        pA = pA.next if pA else headB
        pB = pB.next if pB else headA
    out = []
    while pA:
        out.append(str(pA.val))
        pA = pA.next
    print(' '.join(out))

if __name__ == '__main__':
    main()
