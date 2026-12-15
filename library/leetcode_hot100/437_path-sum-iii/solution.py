# TreeNode 由评测环境提供
def pathSum(root, targetSum):
    # 思路:前缀和加哈希表,统计从上往下和为 target 的路径数
    # 关键:pre 记录根到当前节点的前缀和出现次数
    # 易错:cur - target 的计数累加进答案;回溯时撤销当前计数
    # 复杂度:时间 O(n),空间 O(h),h 为树高
    pre = {0: 1}
    ans = 0

    def dfs(node, cur):
        nonlocal ans
        if not node:
            return
        cur += node.val
        ans += pre.get(cur - targetSum, 0)  # 累加以当前节点为终点的合法路径数
        pre[cur] = pre.get(cur, 0) + 1
        dfs(node.left, cur)
        dfs(node.right, cur)
        pre[cur] -= 1

    dfs(root, 0)
    return ans
