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
    # 思路:后序遍历求最大路径和
    # 输入:第一行 n,随后 n 个节点描述,null 表示空节点
    # 关键:子树贡献与 0 取大,保证路径可随时截断
    # 输出:单个整数
    # 复杂度:时间 O(n),空间 O(h),h 为树高
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    arr = data[1:1 + n]
    root = build(arr)
    ans = float('-inf')

    def dfs(node):
        nonlocal ans
        if not node:
            return 0
        l = max(0, dfs(node.left))
        r = max(0, dfs(node.right))
        ans = max(ans, l + r + node.val)
        return max(l, r) + node.val

    dfs(root)
    print(ans)

if __name__ == "__main__":
    main()
