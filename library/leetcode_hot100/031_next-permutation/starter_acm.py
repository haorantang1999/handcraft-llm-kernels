import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n]))
    # TODO: 原地求下一个排列，输出排列后的数组

if __name__ == "__main__":
    main()
