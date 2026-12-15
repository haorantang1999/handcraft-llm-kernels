import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    height = list(map(int, data[1:1 + n]))
    # TODO: 计算能接的雨水总量并输出

if __name__ == "__main__":
    main()
