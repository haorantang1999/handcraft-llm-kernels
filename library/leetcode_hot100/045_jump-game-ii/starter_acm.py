import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n]))
    # TODO: 输出到达最后一个下标所需的最少跳跃次数（末尾换行）

if __name__ == "__main__":
    main()
