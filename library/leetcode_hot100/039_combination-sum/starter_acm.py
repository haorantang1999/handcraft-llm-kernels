import sys

def main():
    data = sys.stdin.read().split()
    if not data:
        return
    n = int(data[0])
    target = int(data[1])
    candidates = list(map(int, data[2:2 + n]))
    # TODO: 输出所有组合，每个组合一行（元素空格分隔）；无有效组合时输出为空

if __name__ == "__main__":
    main()
