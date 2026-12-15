class Solution {
    // 算法思路：从右向左找第一个 nums[i] < nums[i+1] 的下降点 i
    // 再从右向左找第一个大于 nums[i] 的数与之交换，最后反转 i 之后区间使其升序
    // 易错点：整个序列为降序时 i 为 -1，此时直接反转整个数组
    // 时间复杂度 O(n)，空间复杂度 O(1)
public:
    void nextPermutation(vector<int>& nums) {
        int n = (int)nums.size();
        int i = n - 2;
        while (i >= 0 && nums[i] >= nums[i + 1]) i--;
        if (i >= 0) {
            int j = n - 1;
            while (j > i && nums[j] <= nums[i]) j--;
            swap(nums[i], nums[j]);
        }
        reverse(nums.begin() + i + 1, nums.end());  // 反转后缀得到下一个排列
    }
};
