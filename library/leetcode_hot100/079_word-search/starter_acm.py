import sys

def main():
    data = sys.stdin.read().split()
    if not data:
        return
    m = int(data[0])
    n = int(data[1])
    board = [list(row) for row in data[2:2 + m]]  # 每行一个长度为 n 的字符串
    word = data[2 + m]
    # TODO: 判断 word 是否存在于网格中，输出 true 或 false

if __name__ == "__main__":
    main()
