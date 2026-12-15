import sys

def main():
    # 算法思路: 一次遍历维护历史最低买入价, 并计算每天卖出可得的最大收益。
    # 关键点: 先更新最低价再更新答案, 保证买卖顺序正确。
    # 时间复杂度 O(n), 空间复杂度 O(1)。
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    prices = list(map(int, data[1:1 + n]))
    min_price = float('inf')
    ans = 0
    for p in prices:
        if p < min_price:
            min_price = p
        elif p - min_price > ans:
            ans = p - min_price
    print(ans)

if __name__ == "__main__":
    main()
