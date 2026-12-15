import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n]))
    target = int(data[1 + n])
    # TODO: 实现两数之和，输出两个下标（空格分隔）

if __name__ == "__main__":
    main()
