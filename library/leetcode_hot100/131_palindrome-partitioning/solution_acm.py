import sys

def is_pal(s, i, j):
    # 双指针判断 s 中 [i, j] 闭区间是否为回文串
    while i < j:
        if s[i] != s[j]:
            return False
        i += 1
        j -= 1
    return True

def main():
    # 核心思路：回溯枚举所有回文分割方案，path 记录当前分割片段。
    # 易错点：仅当片段是回文才继续递归；到达末尾时保存 path 副本。
    # 时间复杂度 O(n * 2^n)，空间复杂度 O(n)。
    data = sys.stdin.read().strip().split()
    if not data:
        return
    s = data[0]
    n = len(s)
    res = []
    path = []

    def dfs(start):
        if start == n:
            res.append(path[:])
            return
        for end in range(start, n):
            if is_pal(s, start, end):
                path.append(s[start:end + 1])
                dfs(end + 1)
                path.pop()

    dfs(0)
    for p in res:
        print(' '.join(p))

if __name__ == "__main__":
    main()
