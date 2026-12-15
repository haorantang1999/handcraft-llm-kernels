import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    s = data[0]
    # TODO: 枚举所有回文分割方案，每个方案一行（回文子串用空格分隔）

if __name__ == "__main__":
    main()
