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
    # 思路:后序遍历,左右子树分别查找 p 与 q
    # 输入:第一行 n,随后 n 个节点描述,再两个目标值 p 与 q
    # 关键:左右子树都找到目标时,当前节点即答案
    # 输出:最近公共祖先的节点值
    # 复杂度:时间 O(n),空间 O(h)
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    arr = data[1:1 + n]
    p = int(data[1 + n])
    q = int(data[2 + n])
    root = build(arr)

    def lca(node):
        if not node or node.val == p or node.val == q:
            return node
        left = lca(node.left)
        right = lca(node.right)
        if left and right:
            return node
        return left or right

    print(lca(root).val)

if __name__ == "__main__":
    main()
