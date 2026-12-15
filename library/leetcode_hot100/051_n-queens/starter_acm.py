import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    # TODO: 求解 n 皇后，每个解法一行（棋盘行字符串用空格分隔）

if __name__ == "__main__":
    main()
