# TreeNode 由评测环境提供
def flatten(root):
    # 思路:原地前序展开,把左子树整体移到右子树之前
    # 关键:找到左子树最右节点,将原右子树接到其右侧
    # 易错:每处理完一个节点后左指针置空,再沿右指针前进
    # 复杂度:时间 O(n),空间 O(1)
    cur = root
    while cur:
        if cur.left:
            nxt = cur.left
            pre = nxt
            while pre.right:
                pre = pre.right
            pre.right = cur.right  # 左子树最右节点接上原右子树
            cur.left = None
            cur.right = nxt
        cur = cur.right
