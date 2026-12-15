import sys


def main():
    # 核心思路: 回溯枚举子集，进入每层先把当前 path 记为一个子集。
    # 关键步骤: start 限制只能向后取元素，避免产生重复子集。
    # 易错点: 要在扩展前记录当前路径，否则会漏掉空集等中间结果。
    # 复杂度: 子集共 2^n 个，时间 O(n·2^n)，空间 O(n)。
    data = sys.stdin.read().split()
    if not data:
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n]))
    res = []

    def dfs(start, path):
        res.append(path[:])
        for i in range(start, n):
            path.append(nums[i])
            dfs(i + 1, path)
            path.pop()

    dfs(0, [])
    out = []
    for s in res:
        out.append(' '.join(map(str, s)))
    sys.stdout.write('\n'.join(out) + ('\n' if out else ''))

if __name__ == "__main__":
    main()
