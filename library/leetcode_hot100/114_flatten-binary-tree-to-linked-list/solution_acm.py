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
    # 思路:原地前序展开,再沿右链输出结果
    # 输入:第一行 n,随后 n 个节点描述,null 表示空节点
    # 关键:左子树最右节点作为衔接点,接上原右子树
    # 输出:沿右链输出节点值,空格分隔
    # 复杂度:时间 O(n),空间 O(1)
    data = sys.stdin.read().strip().split()
    if not data:
        print()
        return
    n = int(data[0])
    arr = data[1:1 + n]
    root = build(arr)
    cur = root
    while cur:
        if cur.left:
            nxt = cur.left
            pre = nxt
            while pre.right:
                pre = pre.right
            pre.right = cur.right
            cur.left = None
            cur.right = nxt
        cur = cur.right
    out = []
    cur = root
    while cur:
        out.append(str(cur.val))
        cur = cur.right
    print(' '.join(out))

if __name__ == "__main__":
    main()
