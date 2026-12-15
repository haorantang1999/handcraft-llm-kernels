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
    # 思路:前序定根、中序切分,递归重建二叉树
    # 输入:第一行 n,随后 n 个前序值,再 n 个中序值
    # 关键:哈希表存中序下标;pos 指针顺序取前序根值
    # 输出:层序序列,null 占位,去掉末尾多余的 null
    # 复杂度:时间 O(n),空间 O(n)
    data = sys.stdin.read().strip().split()
    if not data:
        print()
        return
    n = int(data[0])
    preorder = list(map(int, data[1:1 + n]))
    inorder = list(map(int, data[1 + n:1 + 2 * n]))
    if n == 0:
        print()
        return
    idx = {v: i for i, v in enumerate(inorder)}
    pos = 0

    def build_tree(l, r):
        nonlocal pos
        if l > r:
            return None
        val = preorder[pos]
        pos += 1
        node = TreeNode(val)
        m = idx[val]
        node.left = build_tree(l, m - 1)
        node.right = build_tree(m + 1, r)
        return node

    root = build_tree(0, n - 1)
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
