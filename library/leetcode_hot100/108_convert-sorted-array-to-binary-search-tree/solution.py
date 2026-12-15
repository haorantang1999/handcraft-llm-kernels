# TreeNode 由评测环境提供
def sortedArrayToBST(nums):
    # 思路:取中间元素为根,左右区间递归构造,保证树平衡
    # 关键:左闭右闭区间,mid = (l + r) // 2
    # 易错:空区间 l > r 时返回 None
    # 复杂度:时间 O(n),空间 O(log n)
    def build(l, r):
        if l > r:
            return None
        mid = (l + r) // 2  # 取中点保证左右子树平衡
        node = TreeNode(nums[mid])
        node.left = build(l, mid - 1)
        node.right = build(mid + 1, r)
        return node
    return build(0, len(nums) - 1)
