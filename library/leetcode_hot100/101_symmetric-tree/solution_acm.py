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

# 思路：递归判断两棵子树是否互为镜像，即值相等且 a 的左对 b 的右、a 的右对 b 的左。
# 关键点：初始对 root 与 root 自身调用 check，统一处理根节点。
# 易错点：两个节点都为空才是真；只有一个为空则为假。
# 复杂度：时间 O(n)，空间 O(h)，h 为树高（递归栈深度）。
def isSymmetric(root):
    def check(a, b):
        if not a and not b:
            return True
        if not a or not b:
            return False
        return a.val == b.val and check(a.left, b.right) and check(a.right, b.left)

    return check(root, root)

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        print()
        return
    n = int(data[0])
    arr = data[1:1 + n]
    print('true' if isSymmetric(build(arr)) else 'false')

if __name__ == "__main__":
    main()
