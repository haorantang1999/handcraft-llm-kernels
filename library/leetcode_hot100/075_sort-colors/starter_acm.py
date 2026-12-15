import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n]))
    # TODO: 三指针原地排序（0、1、2），输出排序后的数组

if __name__ == "__main__":
    main()
