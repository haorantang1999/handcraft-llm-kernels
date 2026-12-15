import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        print()
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n]))
    # TODO: 输出所有和为 0 且不重复的三元组，每组一行；无结果时输出空行

if __name__ == "__main__":
    main()
