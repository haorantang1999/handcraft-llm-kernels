# TreeNode 由评测环境提供
def levelOrder(root):
    # 思路:BFS 层序遍历,用队列逐层扩展
    # 关键:每轮先记录当前队列长度,只弹出本层节点
    # 易错:空树返回空列表;子节点先左后右入队
    # 复杂度:时间 O(n),空间 O(n)
    if not root:
        return []
    from collections import deque
    q = deque([root])
    out = []
    while q:
        level = []
        for _ in range(len(q)):  # 按当前队列长度切分本层节点
            node = q.popleft()
            level.append(node.val)
            if node.left:
                q.append(node.left)
            if node.right:
                q.append(node.right)
        out.append(level)
    return out
