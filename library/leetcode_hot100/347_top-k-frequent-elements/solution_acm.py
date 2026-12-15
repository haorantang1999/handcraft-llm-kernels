import sys
from collections import Counter

def main():
    # 算法思路: 统计频率后排序取前 k 个高频元素, 结果以空格分隔输出。
    # 关键点: 排序键为负频率加数值, 保证同频率时的输出顺序确定。
    # 时间复杂度 O(n log n), 空间复杂度 O(n)。
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    k = int(data[1])
    nums = list(map(int, data[2:2 + n]))
    cnt = Counter(nums)
    items = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))
    ans = [v for v, _ in items[:k]]
    print(' '.join(map(str, ans)))

if __name__ == "__main__":
    main()
