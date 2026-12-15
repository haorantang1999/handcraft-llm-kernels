class Trie {
        // 核心思路: 字典树，节点用哈希表存子节点，并用 isEnd 标记单词结尾。
        // 关键步骤: insert 沿路径建节点，search 要求走到结尾且 isEnd 为真。
        // 易错点: startsWith 不检查 isEnd，只要求前缀路径存在。
        // 复杂度: 三个操作均为 O(L)，L 为单词长度，空间 O(总字符数)。
public:
    Trie() : isEnd(false) {}

    void insert(string word) {
        Trie* node = this;
        for (char ch : word) {
            if (!node->children.count(ch)) node->children[ch] = new Trie();
            node = node->children[ch];
        }
        node->isEnd = true;
    }

    bool search(string word) {
        Trie* node = this;
        for (char ch : word) {
            if (!node->children.count(ch)) return false;
            node = node->children[ch];
        }
        return node->isEnd;
    }

    bool startsWith(string prefix) {
        Trie* node = this;
        for (char ch : prefix) {
            if (!node->children.count(ch)) return false;
            node = node->children[ch];
        }
        return true;
    }

private:
    unordered_map<char, Trie*> children;
    bool isEnd;
};
