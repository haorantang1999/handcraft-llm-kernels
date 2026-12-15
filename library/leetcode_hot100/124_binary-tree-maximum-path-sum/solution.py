# TreeNode 由评测环境提供
def maxPathSum(root):
    # 思路:后序遍历,统计经过每个节点的最大路径和
    # 关键:子树贡献先与 0 取大,丢弃负数贡献
    # 易错:ans 初始化为负无穷,处理全负节点的情况
    # 复杂度:时间 O(n),空间 O(h),h 为树高
    ans = float('-inf')

    def dfs(node):
        nonlocal ans
        if not node:
            return 0
        l = max(0, dfs(node.left))
        r = max(0, dfs(node.right))
        ans = max(ans, l + r + node.val)  # 更新经过当前节点的最大路径和
        return max(l, r) + node.val

    dfs(root)
    return ans
