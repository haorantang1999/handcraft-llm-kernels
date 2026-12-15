import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        print()
        return
    n = int(data[0])
    intervals = []
    idx = 1
    for _ in range(n):
        l = int(data[idx])
        r = int(data[idx + 1])
        idx += 2
        intervals.append([l, r])
    # TODO: 合并重叠区间并逐行输出（每行两个整数，空格分隔）；无区间时输出空行

if __name__ == "__main__":
    main()
