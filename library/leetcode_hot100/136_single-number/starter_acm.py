import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n]))
    # TODO: 用异或找出只出现一次的数并输出

if __name__ == "__main__":
    main()
