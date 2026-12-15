import sys

class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val = val
        self.left = left
        self.right = right

def build(arr):
    if not arr or arr[0] == 'null':
        return None
    root = TreeNode(int(arr[0]))
    q = [root]
    i = 1
    while q and i < len(arr):
        cur = q.pop(0)
        if i < len(arr) and arr[i] != 'null':
            cur.left = TreeNode(int(arr[i]))
            q.append(cur.left)
        i += 1
        if i < len(arr) and arr[i] != 'null':
            cur.right = TreeNode(int(arr[i]))
            q.append(cur.right)
        i += 1
    return root

def main():
    # 思路:每次取区间中点建根,递归构造左右子树
    # 输入:第一行 n,随后 n 个升序整数
    # 关键:左闭右闭区间;层序输出时 null 占位
    # 输出:层序序列,去掉末尾多余的 null
    # 复杂度:时间 O(n),空间 O(log n)
    data = sys.stdin.read().strip().split()
    if not data:
        print()
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n]))

    def build_bst(l, r):
        if l > r:
            return None
        mid = (l + r) // 2
        node = TreeNode(nums[mid])
        node.left = build_bst(l, mid - 1)
        node.right = build_bst(mid + 1, r)
        return node

    root = build_bst(0, n - 1)
    if not root:
        print()
        return
    q = [root]
    out = []
    while q:
        cur = q.pop(0)
        if cur is None:
            out.append('null')
            continue
        out.append(str(cur.val))
        q.append(cur.left)
        q.append(cur.right)
    while out and out[-1] == 'null':
        out.pop()
    print(' '.join(out))

if __name__ == "__main__":
    main()
