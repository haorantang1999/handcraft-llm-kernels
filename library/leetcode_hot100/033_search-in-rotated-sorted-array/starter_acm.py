import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n]))
    target = int(data[1 + n])
    # TODO: 二分搜索旋转数组，输出下标（不存在输出 -1）

if __name__ == "__main__":
    main()
