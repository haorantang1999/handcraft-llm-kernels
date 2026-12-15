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
    # 思路:前序限界检查,节点值必须落在 (lo, hi) 开区间
    # 输入:第一行 n,随后 n 个节点描述,null 表示空节点
    # 关键:左子树收紧上界,右子树收紧下界,递归向下传递
    # 输出:true 或 false,空树输出 true
    # 复杂度:时间 O(n),空间 O(h),h 为树高
    data = sys.stdin.read().strip().split()
    if not data:
        print('true')
        return
    n = int(data[0])
    arr = data[1:1 + n]
    root = build(arr)

    def check(node, lo, hi):
        if not node:
            return True
        if not (lo < node.val < hi):
            return False
        return check(node.left, lo, node.val) and check(node.right, node.val, hi)

    print('true' if check(root, float('-inf'), float('inf')) else 'false')

if __name__ == "__main__":
    main()
