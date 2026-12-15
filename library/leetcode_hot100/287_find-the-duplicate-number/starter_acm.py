import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n + 1]))
    # TODO: 用快慢指针找出重复的数并输出

if __name__ == "__main__":
    main()
