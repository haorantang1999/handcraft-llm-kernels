import sys
from collections import deque

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    k = int(data[1])
    nums = list(map(int, data[2:2 + n]))
    # 核心思路：维护单调递减队列（存下标），队首始终是当前窗口最大值。
    # 关键步骤：入队前弹出队尾所有不大于当前值的下标；滑出窗口的下标
    # （即 q[0] <= i-k）从队首弹出；i >= k-1 后每步记录一次队首值。
    # 复杂度：时间 O(n)（每个下标进出队列各一次），空间 O(k)。
    q = deque()
    res = []
    for i, v in enumerate(nums):
        while q and nums[q[-1]] <= v:
            q.pop()
        q.append(i)
        if q[0] <= i - k:
            q.popleft()
        if i >= k - 1:
            res.append(nums[q[0]])
    print(' '.join(map(str, res)))

if __name__ == "__main__":
    main()
