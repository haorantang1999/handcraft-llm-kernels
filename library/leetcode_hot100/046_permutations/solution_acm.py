import sys


def main():
    # 核心思路: 回溯生成全排列，用 used 数组标记哪些下标已被选取。
    # 关键步骤: 每层按下标递增顺序尝试未用元素，递归返回后撤销选择。
    # 易错点: 撤销时必须同时弹出 path 并复位 used，保证现场完全还原。
    # 复杂度: 时间 O(n·n!)，空间 O(n) 递归栈。
    data = sys.stdin.read().split()
    if not data:
        print()
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n]))
    res = []
    used = [False] * n

    def dfs(path):
        if len(path) == n:
            res.append(path[:])
            return
        for i in range(n):
            if not used[i]:
                used[i] = True
                path.append(nums[i])
                dfs(path)
                path.pop()
                used[i] = False

    dfs([])
    out = []
    for p in res:
        out.append(' '.join(map(str, p)))
    sys.stdout.write('\n'.join(out) + ('\n' if out else ''))

if __name__ == "__main__":
    main()
