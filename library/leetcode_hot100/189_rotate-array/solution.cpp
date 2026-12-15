class Solution {
public:
    void rotate(vector<int>& nums, int k) {
        // 核心思路：三次翻转实现右移 k 位——先整体反转，再反转前 k 段
        // 与后 n-k 段，等价于把末尾 k 个元素搬到数组头部。
        // 关键步骤：先对 k 取模 n，避免 k 大于数组长度时越界或多余翻转。
        // 复杂度：时间 O(n)，空间 O(1)。
        int n = (int)nums.size();
        if (n == 0) return;
        k %= n;
        reverse(nums.begin(), nums.end());
        reverse(nums.begin(), nums.begin() + k);
        reverse(nums.begin() + k, nums.end());
    }
};
