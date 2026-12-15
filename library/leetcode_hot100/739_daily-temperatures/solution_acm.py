import sys

def main():
    # 算法思路: 单调栈从右向左求每个温度距离下一个更高温度的天数。
    # 关键点: 栈内温度严格递减; 没有更高温度时答案保持为 0。
    # 时间复杂度 O(n), 空间复杂度 O(n)。
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    temps = list(map(int, data[1:1 + n]))
    ans = [0] * n
    stack = []
    for i in range(n - 1, -1, -1):
        while stack and temps[stack[-1]] <= temps[i]:
            stack.pop()
        if stack:
            ans[i] = stack[-1] - i
        stack.append(i)
    print(' '.join(map(str, ans)))

if __name__ == "__main__":
    main()
