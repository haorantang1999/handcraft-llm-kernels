// TreeNode 由评测环境提供
class Solution {
    // 思路:BFS 层序遍历,队列逐层扩展
    // 关键:先记录本层大小 sz,循环 sz 次完成分层
    // 易错:空树直接返回空结果
    // 复杂度:时间 O(n),空间 O(n)
public:
    vector<vector<int>> levelOrder(TreeNode* root) {
        vector<vector<int>> out;
        if (!root) return out;
        queue<TreeNode*> q;
        q.push(root);
        while (!q.empty()) {
            int sz = (int)q.size();
            vector<int> level;
            for (int i = 0; i < sz; i++) {  // 循环 sz 次,只处理本层节点
                TreeNode* cur = q.front(); q.pop();
                level.push_back(cur->val);
                if (cur->left) q.push(cur->left);
                if (cur->right) q.push(cur->right);
            }
            out.push_back(level);
        }
        return out;
    }
};
