import sys


class Trie:
    # 核心思路: 字典树，节点用字典存子节点，并用 is_end 标记单词结尾。
    # 关键步骤: insert 沿路径建节点，search 要求走到结尾且 is_end 为真。
    # 易错点: startsWith 不检查 is_end，只要求前缀路径存在。
    # 复杂度: 三个操作均为 O(L)，L 为单词长度，空间 O(总字符数)。
    def __init__(self):
        self.children = {}
        self.is_end = False

    def insert(self, word):
        node = self
        for ch in word:
            if ch not in node.children:
                node.children[ch] = Trie()
            node = node.children[ch]
        node.is_end = True

    def search(self, word):
        node = self
        for ch in word:
            if ch not in node.children:
                return False
            node = node.children[ch]
        return node.is_end

    def startsWith(self, prefix):
        node = self
        for ch in prefix:
            if ch not in node.children:
                return False
            node = node.children[ch]
        return True


def main():
    data = sys.stdin.read().split()
    if not data:
        return
    m = int(data[0])
    t = Trie()
    out = []
    idx = 1
    for _ in range(m):
        op = data[idx]
        word = data[idx + 1]
        idx += 2
        if op == 'insert':
            t.insert(word)
        elif op == 'search':
            out.append('true' if t.search(word) else 'false')
        else:  # startsWith
            out.append('true' if t.startsWith(word) else 'false')
    sys.stdout.write('\n'.join(out) + ('\n' if out else ''))

if __name__ == "__main__":
    main()
