import sys


def main():
    # 核心思路: 回溯搜索，从任意格子出发沿四个方向逐字符匹配 word。
    # 关键步骤: 越界或字符不匹配立即返回 False，匹配完最后一个字符即成功。
    # 易错点: 访问过的格子要标记为 #，回溯后必须恢复原字符。
    # 复杂度: 时间 O(m·n·3^k)，空间 O(k) 递归栈，k 为单词长度。
    data = sys.stdin.read().split()
    if not data:
        return
    m = int(data[0])
    n = int(data[1])
    board = [list(row) for row in data[2:2 + m]]
    word = data[2 + m]
    dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)]

    def dfs(i, j, k):
        if i < 0 or i >= m or j < 0 or j >= n or board[i][j] != word[k]:
            return False
        if k == len(word) - 1:
            return True
        board[i][j] = '#'
        for di, dj in dirs:
            if dfs(i + di, j + dj, k + 1):
                return True
        board[i][j] = word[k]
        return False

    found = False
    for i in range(m):
        for j in range(n):
            if dfs(i, j, 0):
                found = True
                break
        if found:
            break
    print('true' if found else 'false')

if __name__ == "__main__":
    main()
