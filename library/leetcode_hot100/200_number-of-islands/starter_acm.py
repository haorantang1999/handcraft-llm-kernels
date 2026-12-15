import sys

def main():
    data = sys.stdin.read().split()
    if not data:
        return
    m = int(data[0])
    n = int(data[1])
    grid = data[2:2 + m]  # 每行一个长度为 n 的字符串
    # TODO: 统计岛屿数量并输出

if __name__ == "__main__":
    main()
