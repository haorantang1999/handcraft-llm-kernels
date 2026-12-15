# TreeNode 由评测环境提供，请勿重复定义
# 思路：递归判断两棵子树是否互为镜像，即值相等且 a 的左对 b 的右、a 的右对 b 的左。
# 关键点：初始对 root 与 root 自身调用 check，统一处理根节点。
# 易错点：两个节点都为空才是真；只有一个为空则为假。
# 复杂度：时间 O(n)，空间 O(h)，h 为树高（递归栈深度）。
def isSymmetric(root):
    # 两棵子树互为镜像：a 的左对 b 的右，a 的右对 b 的左
    def check(a, b):
        if not a and not b:
            return True
        if not a or not b:
            return False
        return a.val == b.val and check(a.left, b.right) and check(a.right, b.left)

    return check(root, root)
