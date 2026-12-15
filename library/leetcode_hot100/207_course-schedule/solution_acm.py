import sys
from collections import deque


def main():
    # 核心思路: 拓扑排序判环，能排完所有课程说明不存在循环依赖。
    # 关键步骤: 建邻接表与入度表，反复取出入度为 0 的课程并更新后继入度。
    # 易错点: 入度减到 0 才入队，否则同一节点重复入队会破坏计数。
    # 复杂度: 时间 O(V + E)，空间 O(V + E)。
    data = sys.stdin.read().split()
    if not data:
        return
    n = int(data[0])
    m = int(data[1])
    prerequisites = []
    idx = 2
    for _ in range(m):
        a = int(data[idx])
        b = int(data[idx + 1])
        idx += 2
        prerequisites.append([a, b])

    g = [[] for _ in range(n)]
    indeg = [0] * n
    for a, b in prerequisites:
        g[b].append(a)
        indeg[a] += 1
    q = deque([i for i in range(n) if indeg[i] == 0])
    cnt = 0
    while q:
        u = q.popleft()
        cnt += 1
        for v in g[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    print('true' if cnt == n else 'false')

if __name__ == "__main__":
    main()
