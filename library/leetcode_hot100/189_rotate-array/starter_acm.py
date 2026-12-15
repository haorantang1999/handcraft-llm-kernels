import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    k = int(data[1])
    nums = list(map(int, data[2:2 + n]))
    # TODO: 原地向右轮转 k 位并输出（空格分隔，末尾换行）

if __name__ == "__main__":
    main()
