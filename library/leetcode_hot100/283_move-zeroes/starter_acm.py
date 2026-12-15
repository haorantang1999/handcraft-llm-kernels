import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        print()
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n]))
    # TODO: 原地将 0 移到末尾，输出移动后的数组（空格分隔）

if __name__ == "__main__":
    main()
