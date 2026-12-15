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

# 思路：自顶向下递归，先交换当前节点的左右子树，再递归处理左右子树。
# 易错点：空节点直接返回，交换与递归的顺序不影响结果。
# 复杂度：时间 O(n)，空间 O(h)，h 为树高（递归栈深度）。
def invertTree(root):
    if not root:
        return None
    root.left, root.right = root.right, root.left
    invertTree(root.left)
    invertTree(root.right)
    return root

def level_order(root):
    # 层序输出，空节点记 null，末尾的 null 省略
    out = []
    q = [root]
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
    return out

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        print()
        return
    n = int(data[0])
    arr = data[1:1 + n]
    root = invertTree(build(arr))
    print(' '.join(level_order(root)))

if __name__ == "__main__":
    main()
