class Solution {
public:
    bool canFinish(int numCourses, vector<vector<int>>& prerequisites) {
        // 核心思路: 拓扑排序判环，能排完所有课程说明不存在循环依赖。
        // 关键步骤: 建邻接表与入度表，反复取出入度为 0 的课程并更新后继入度。
        // 易错点: 入度减到 0 才入队，否则同一节点重复入队会破坏计数。
        // 复杂度: 时间 O(V + E)，空间 O(V + E)。
        vector<vector<int>> g(numCourses);
        vector<int> indeg(numCourses, 0);
        for (auto& e : prerequisites) {
            g[e[1]].push_back(e[0]);  // 先修边 e[1] -> e[0]
            indeg[e[0]]++;
        }
        queue<int> q;
        for (int i = 0; i < numCourses; i++)
            if (indeg[i] == 0) q.push(i);
        int cnt = 0;
        while (!q.empty()) {
            int u = q.front(); q.pop();
            cnt++;
            for (int v : g[u])
                if (--indeg[v] == 0) q.push(v);
        }
        return cnt == numCourses;
    }
};
