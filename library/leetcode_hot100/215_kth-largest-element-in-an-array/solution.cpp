class Solution {
public:
    // 算法思路: 小根堆。堆中始终保存最大的 k 个元素, 堆顶即第 k 大。
    // 关键点: 新元素大于堆顶时才弹出并入堆, 保证堆容量恒为 k。
    // 时间复杂度 O(n log k), 空间复杂度 O(k)。
    int findKthLargest(vector<int>& nums, int k) {
        priority_queue<int, vector<int>, greater<int>> pq;  // 大小为 k 的小根堆
        for (int i = 0; i < k; i++) pq.push(nums[i]);
        for (int i = k; i < (int)nums.size(); i++) {
            if (nums[i] > pq.top()) { pq.pop(); pq.push(nums[i]); }
        }
        return pq.top();
    }
};
