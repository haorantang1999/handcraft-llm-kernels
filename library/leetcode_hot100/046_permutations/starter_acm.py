import sys

def main():
    data = sys.stdin.read().split()
    if not data:
        print()
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n]))
    # TODO: 输出所有全排列，每个排列一行（元素空格分隔）；n 为 0 时输出一个空行

if __name__ == "__main__":
    main()
