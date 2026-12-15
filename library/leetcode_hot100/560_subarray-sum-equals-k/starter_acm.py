import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n]))
    k = int(data[1 + n])
    # TODO: 统计和为 k 的连续子数组个数并输出

if __name__ == "__main__":
    main()
