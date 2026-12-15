# TreeNode 由评测环境提供
def lowestCommonAncestor(root, p, q):
    # 思路:后序遍历,自底向上返回命中的目标节点
    # 关键:左右子树都非空时,当前节点即最近公共祖先
    # 易错:p 或 q 之一可能是祖先,命中即返回
    # 复杂度:时间 O(n),空间 O(h),h 为树高
    def lca(node):
        if not node or node.val == p or node.val == q:
            return node
        left = lca(node.left)
        right = lca(node.right)
        if left and right:  # 两侧各命中一个目标,当前节点是最近公共祖先
            return node
        return left or right
    return lca(root).val
