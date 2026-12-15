def findKthLargest(nums, k):
    # 算法思路: 小根堆。维护大小为 k 的堆, 堆顶即当前第 k 大的元素。
    # 关键点: 只保留最大的 k 个; 新元素大于堆顶时用 heapreplace 一步完成替换。
    # 时间复杂度 O(n log k), 空间复杂度 O(k)。
    import heapq
    heap = nums[:k]                # 维护大小为 k 的小根堆
    heapq.heapify(heap)
    for x in nums[k:]:
        if x > heap[0]:
            heapq.heapreplace(heap, x)
    return heap[0]
