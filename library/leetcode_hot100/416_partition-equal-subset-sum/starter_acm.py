import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n]))
    # TODO: 判断能否分割成两个和相等的子集，输出 true 或 false，末尾换行

if __name__ == "__main__":
    main()
