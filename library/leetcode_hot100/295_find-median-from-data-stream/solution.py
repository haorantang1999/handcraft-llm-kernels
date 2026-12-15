import heapq

class MedianFinder:
    # 算法思路: 双堆。lo 为较小一半的大根堆 (存负数模拟), hi 为较大一半的小根堆, 两堆大小差不超过 1。
    # 关键点: addNum 先入 lo 再转入 hi 保持两半有序; hi 更大时回拨一个到 lo 保证平衡。
    # 中位数为 lo 堆顶或两堆顶平均值。
    # 时间复杂度: addNum O(log n), findMedian O(1); 空间复杂度 O(n)。
    def __init__(self):
        self.lo = []   # 较小一半，大根堆（取负）
        self.hi = []   # 较大一半，小根堆

    def addNum(self, num: int) -> None:
        heapq.heappush(self.lo, -num)
        heapq.heappush(self.hi, -heapq.heappop(self.lo))
        if len(self.hi) > len(self.lo):
            heapq.heappush(self.lo, -heapq.heappop(self.hi))

    def findMedian(self) -> float:
        if len(self.lo) > len(self.hi):
            return -self.lo[0]
        return (-self.lo[0] + self.hi[0]) / 2.0
