# TreeNode 由评测环境提供
def kthSmallest(root, k):
    # 思路:中序遍历 BST 得到升序序列,第 k 个即答案
    # 关键:显式栈模拟中序,先一路向左再回退
    # 易错:每弹出一个节点 k 减一,减到 0 时返回
    # 复杂度:时间 O(h + k),空间 O(h),h 为树高
    st = []
    cur = root
    while cur or st:
        while cur:
            st.append(cur)
            cur = cur.left
        cur = st.pop()
        k -= 1
        if k == 0:  # 第 k 个出栈节点即答案
            return cur.val
        cur = cur.right
