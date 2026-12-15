import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n]))
    target = int(data[1 + n])
    # TODO: 二分查找插入位置，输出下标

if __name__ == "__main__":
    main()
