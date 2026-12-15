class Solution {
public:
    int firstMissingPositive(vector<int>& nums) {
        // 核心思路：原地哈希，把值 x（1<=x<=n）放到下标 x-1 处，
        // 使 nums[i] == i+1，缺失的最小正整数即可按下标判断。
        // 关键步骤：while 反复交换直到目标就位或越界；最后找第一个
        // nums[i] != i+1 的位置，若全部就位则答案是 n+1。
        // 复杂度：时间 O(n)，空间 O(1)。
        int n = (int)nums.size();
        for (int i = 0; i < n; i++) {
            while (nums[i] >= 1 && nums[i] <= n && nums[nums[i] - 1] != nums[i]) {
                swap(nums[i], nums[nums[i] - 1]);
            }
        }
        for (int i = 0; i < n; i++) {
            if (nums[i] != i + 1) return i + 1;
        }
        return n + 1;
    }
};
