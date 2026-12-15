import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n]))
    target = int(data[1 + n])
    # TODO: 二分查找第一个与最后一个位置，输出两个下标（不存在输出 -1 -1）

if __name__ == "__main__":
    main()
