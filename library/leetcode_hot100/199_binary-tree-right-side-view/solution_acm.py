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
    # 思路:BFS 层序遍历,收集每层最右节点
    # 输入:第一行 n,随后 n 个节点描述,null 表示空节点
    # 关键:弹出到本层最后一个节点时记录其值
    # 输出:右视图节点值,空格分隔
    # 复杂度:时间 O(n),空间 O(n)
    data = sys.stdin.read().strip().split()
    if not data:
        print()
        return
    n = int(data[0])
    arr = data[1:1 + n]
    root = build(arr)
    if not root:
        print()
        return
    q = [root]
    out = []
    while q:
        size = len(q)
        for i in range(size):
            cur = q.pop(0)
            if i == size - 1:
                out.append(str(cur.val))
            if cur.left:
                q.append(cur.left)
            if cur.right:
                q.append(cur.right)
    print(' '.join(out))

if __name__ == "__main__":
    main()
