import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    s = data[0]
    m = int(data[1])
    word_dict = data[2:2 + m]
    # TODO: 判断 s 能否由字典中的单词拼接而成，输出 true 或 false，末尾换行

if __name__ == "__main__":
    main()
