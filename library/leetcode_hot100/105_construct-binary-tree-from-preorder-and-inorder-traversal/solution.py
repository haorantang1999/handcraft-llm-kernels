# TreeNode 由评测环境提供
def buildTree(preorder, inorder):
    # 思路:前序首元素为根,中序定位后切分左右子树
    # 关键:哈希表记录中序下标,避免每次线性查找
    # 易错:pos 用 nonlocal 声明,先递归左子树再右子树
    # 复杂度:时间 O(n),空间 O(n)
    idx = {v: i for i, v in enumerate(inorder)}
    pos = 0

    def build(l, r):
        nonlocal pos
        if l > r:
            return None
        val = preorder[pos]
        pos += 1
        node = TreeNode(val)
        m = idx[val]  # 中序定位根,切分左右子树
        node.left = build(l, m - 1)
        node.right = build(m + 1, r)
        return node

    return build(0, len(inorder) - 1)
