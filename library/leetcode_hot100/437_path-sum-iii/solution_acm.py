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
    # 思路:前缀和哈希法统计路径和等于 target 的条数
    # 输入:第一行 n,随后 n 个节点描述,最后是目标值
    # 关键:pre 初始含 0:1,回溯时递减当前前缀和计数
    # 输出:满足条件的路径条数
    # 复杂度:时间 O(n),空间 O(h)
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    arr = data[1:1 + n]
    target = int(data[1 + n])
    root = build(arr)
    pre = {0: 1}
    ans = 0

    def dfs(node, cur):
        nonlocal ans
        if not node:
            return
        cur += node.val
        ans += pre.get(cur - target, 0)
        pre[cur] = pre.get(cur, 0) + 1
        dfs(node.left, cur)
        dfs(node.right, cur)
        pre[cur] -= 1

    dfs(root, 0)
    print(ans)

if __name__ == "__main__":
    main()
