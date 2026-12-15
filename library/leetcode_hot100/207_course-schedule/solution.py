from collections import deque


def canFinish(numCourses, prerequisites):
    # 核心思路: 拓扑排序判环，能排完所有课程说明不存在循环依赖。
    # 关键步骤: 建邻接表与入度表，反复取出入度为 0 的课程并更新后继入度。
    # 易错点: 入度减到 0 才入队，否则同一节点重复入队会破坏计数。
    # 复杂度: 时间 O(V + E)，空间 O(V + E)。
    g = [[] for _ in range(numCourses)]
    indeg = [0] * numCourses
    for a, b in prerequisites:
        g[b].append(a)   # 先修边 b -> a
        indeg[a] += 1
    q = deque([i for i in range(numCourses) if indeg[i] == 0])
    cnt = 0
    while q:
        u = q.popleft()
        cnt += 1
        for v in g[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    # 能拓扑排序出全部课程则无环
    return cnt == numCourses
