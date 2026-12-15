import sys

def main():
    # 算法思路: 单调栈求直方图最大矩形面积, 对每个高度找到左右边界并计算。
    # 关键点: 栈存下标保持高度递增, 末尾哨兵 0 保证所有元素被弹出。
    # 时间复杂度 O(n), 空间复杂度 O(n)。
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    heights = list(map(int, data[1:1 + n]))
    h = heights + [0]
    stack = [-1]
    ans = 0
    for i, v in enumerate(h):
        while stack[-1] != -1 and h[stack[-1]] > v:
            idx = stack.pop()
            ans = max(ans, h[idx] * (i - stack[-1] - 1))
        stack.append(i)
    print(ans)

if __name__ == "__main__":
    main()
