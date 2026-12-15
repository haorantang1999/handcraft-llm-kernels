import sys


def main():
    # 核心思路: 回溯加剪枝，每个数可以重复选取，用 start 限制下标只增不减。
    # 关键步骤: remain 减到 0 时记录答案，候选值大于 remain 时跳过该分支。
    # 易错点: 递归时仍传当前下标 i，才能让同一个数字被重复使用。
    # 复杂度: 最坏指数级时间，空间 O(target / min(candidates)) 递归深度。
    data = sys.stdin.read().split()
    if not data:
        return
    n = int(data[0])
    target = int(data[1])
    candidates = list(map(int, data[2:2 + n]))
    res = []

    def dfs(start, remain, path):
        if remain == 0:
            res.append(path[:])
            return
        for i in range(start, n):
            if candidates[i] > remain:
                continue
            path.append(candidates[i])
            dfs(i, remain - candidates[i], path)
            path.pop()

    dfs(0, target, [])
    out = []
    for p in res:
        out.append(' '.join(map(str, p)))
    sys.stdout.write('\n'.join(out) + ('\n' if out else ''))

if __name__ == "__main__":
    main()
