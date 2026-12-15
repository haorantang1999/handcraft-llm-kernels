import sys

class Trie:
    # TODO: 实现 Trie（insert / search / startsWith）

def main():
    data = sys.stdin.read().split()
    if not data:
        return
    m = int(data[0])
    # TODO: 依次处理 m 个操作（insert 单词 / search 单词 / startsWith 前缀），
    #       输出所有 search 与 startsWith 的结果（true/false），每个一行

if __name__ == "__main__":
    main()
