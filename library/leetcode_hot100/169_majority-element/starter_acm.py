import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n]))
    # TODO: 用摩尔投票找出多数元素并输出

if __name__ == "__main__":
    main()
