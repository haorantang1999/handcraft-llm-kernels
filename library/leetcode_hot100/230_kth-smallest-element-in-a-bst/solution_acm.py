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
    # 思路:中序遍历 BST,计数到 k 即输出
    # 输入:第一行 n,随后 n 个节点描述,最后是 k
    # 关键:显式栈模拟中序遍历,先一路向左
    # 输出:第 k 小元素的值
    # 复杂度:时间 O(h + k),空间 O(h)
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    arr = data[1:1 + n]
    k = int(data[1 + n])
    root = build(arr)
    st = []
    cur = root
    while cur or st:
        while cur:
            st.append(cur)
            cur = cur.left
        cur = st.pop()
        k -= 1
        if k == 0:
            print(cur.val)
            return
        cur = cur.right

if __name__ == "__main__":
    main()
