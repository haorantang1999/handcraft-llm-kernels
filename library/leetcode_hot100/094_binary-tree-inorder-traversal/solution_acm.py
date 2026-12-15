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

# 思路：递归深度优先遍历，按左子树、根、右子树的顺序收集节点值。
# 易错点：空节点直接返回；左根右的访问顺序不能颠倒。
# 复杂度：时间 O(n)，空间 O(n)（递归栈与结果数组）。
def main():
    data = sys.stdin.read().strip().split()
    if not data:
        print()
        return
    n = int(data[0])
    arr = data[1:1 + n]
    root = build(arr)
    out = []

    def dfs(node):
        if not node:
            return
        dfs(node.left)
        out.append(str(node.val))
        dfs(node.right)

    dfs(root)
    print(' '.join(out))

if __name__ == "__main__":
    main()
