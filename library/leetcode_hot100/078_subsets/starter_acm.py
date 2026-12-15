import sys

def main():
    data = sys.stdin.read().split()
    if not data:
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n]))
    # TODO: 输出所有子集，每个子集一行（元素空格分隔）；空子集输出空行

if __name__ == "__main__":
    main()
