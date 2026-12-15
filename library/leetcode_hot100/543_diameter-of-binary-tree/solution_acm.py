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

# 思路：后序遍历求每个节点的左右子树深度，经过该节点的最长路径为左深加右深。
# 关键点：用全局变量 best 记录所有节点路径的最大值，直径不一定经过根节点。
# 易错点：函数返回的是子树最大深度，路径长度只用于更新 best。
# 复杂度：时间 O(n)，空间 O(h)，h 为树高（递归栈深度）。
def diameterOfBinaryTree(root):
    best = 0

    def depth(node):
        nonlocal best
        if not node:
            return 0
        l = depth(node.left)
        r = depth(node.right)
        best = max(best, l + r)
        return 1 + max(l, r)

    depth(root)
    return best

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        print()
        return
    n = int(data[0])
    arr = data[1:1 + n]
    print(diameterOfBinaryTree(build(arr)))

if __name__ == "__main__":
    main()
