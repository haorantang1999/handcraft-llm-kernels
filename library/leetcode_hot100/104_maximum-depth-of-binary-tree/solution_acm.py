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

# 思路：递归计算树高，空树深度为 0，否则为左右子树最大深度加 1。
# 易错点：递归出口必须处理空节点，叶子节点深度为 1。
# 复杂度：时间 O(n)，空间 O(h)，h 为树高（递归栈深度）。
def maxDepth(root):
    if not root:
        return 0
    return 1 + max(maxDepth(root.left), maxDepth(root.right))

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        print()
        return
    n = int(data[0])
    arr = data[1:1 + n]
    print(maxDepth(build(arr)))

if __name__ == "__main__":
    main()
