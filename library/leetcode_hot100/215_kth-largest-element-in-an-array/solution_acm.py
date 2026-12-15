import sys
import heapq

def main():
    # 算法思路: 小根堆维护前 k 大的元素, 堆顶即第 k 大。
    # 关键点: 新元素大于堆顶时才替换, 保证堆始终是最大的 k 个。
    # 时间复杂度 O(n log k), 空间复杂度 O(k)。
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    k = int(data[1])
    nums = list(map(int, data[2:2 + n]))
    heap = nums[:k]
    heapq.heapify(heap)
    for x in nums[k:]:
        if x > heap[0]:
            heapq.heapreplace(heap, x)
    print(heap[0])

if __name__ == "__main__":
    main()
