import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    k = int(data[1])
    nums = list(map(int, data[2:2 + n]))
    # TODO: 输出第 k 大的元素（末尾换行）

if __name__ == "__main__":
    main()
