import sys


def main():
    # 核心思路: 回溯生成合法括号串，任何前缀的右括号数都不超过左括号数。
    # 关键步骤: open_cnt 与 close_cnt 统计已放括号数，长度到 2n 时收束。
    # 易错点: 只有 close_cnt 小于 open_cnt 时才允许放右括号，保证合法性。
    # 复杂度: 结果数为卡特兰数，时间 O(4^n / sqrt(n))，空间 O(n)。
    data = sys.stdin.read().split()
    if not data:
        return
    n = int(data[0])
    res = []

    def dfs(open_cnt, close_cnt, path):
        if len(path) == 2 * n:
            res.append(''.join(path))
            return
        if open_cnt < n:
            path.append('(')
            dfs(open_cnt + 1, close_cnt, path)
            path.pop()
        if close_cnt < open_cnt:
            path.append(')')
            dfs(open_cnt, close_cnt + 1, path)
            path.pop()

    dfs(0, 0, [])
    for s in res:
        print(s)

if __name__ == "__main__":
    main()
