// TreeNode 由评测环境提供
class Solution {
    // 思路:取区间中点建根,递归构造,树高保持 log n
    // 关键:左闭右闭区间,空区间返回空指针
    // 易错:mid 用整数除法取左中位
    // 复杂度:时间 O(n),空间 O(log n)
public:
    TreeNode* sortedArrayToBST(vector<int>& nums) {
        return build(nums, 0, (int)nums.size() - 1);
    }
    TreeNode* build(vector<int>& nums, int l, int r) {
        if (l > r) return nullptr;
        int mid = (l + r) / 2;  // 取中点保持树高平衡
        TreeNode* node = new TreeNode(nums[mid]);
        node->left = build(nums, l, mid - 1);
        node->right = build(nums, mid + 1, r);
        return node;
    }
};
