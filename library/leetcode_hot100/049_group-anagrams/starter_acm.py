import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        print()
        return
    n = int(data[0])
    strs = data[1:1 + n]
    # TODO: 将字母异位词分组，每组一行（组内空格分隔）

if __name__ == "__main__":
    main()
