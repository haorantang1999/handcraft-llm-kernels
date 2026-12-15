# TreeNode 由评测环境提供
def rightSideView(root):
    # 思路:BFS 层序遍历,每层最后一个节点即右视图节点
    # 关键:用当前层长度判断是否为本层最后一个节点
    # 易错:空树返回空列表
    # 复杂度:时间 O(n),空间 O(n)
    if not root:
        return []
    from collections import deque
    q = deque([root])
    out = []
    while q:
        size = len(q)
        for i in range(size):
            node = q.popleft()
            if i == size - 1:  # 本层最后一个节点即右视图节点
                out.append(node.val)
            if node.left:
                q.append(node.left)
            if node.right:
                q.append(node.right)
    return out
