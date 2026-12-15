"""T0-03 · 手写 Byte-Pair Encoding (BPE) 词表训练与编码循环 —— 空白手撕模板。

请在完全不使用 AI 补全的情况下完成实现。只允许修改本文件。

函数契约
--------
    train_and_encode_bpe(corpus, num_merges, text) -> list[int]

    输入:
        corpus:     list[str]，训练语料（每个元素是一个词/句；重复词按出现次数加权）
        num_merges: int，最多执行的合并轮数；必须 >= 0
        text:       str，待编码文本

    输出:
        list[int]：text 编码后的 token id 序列

训练规则
--------
1. 初始字母表 = corpus 中出现过的所有字符，按 Unicode 码点升序分配 id 0..A-1。
2. 每一轮统计所有相邻 pair 的加权频次：每个相邻窗口各计一次（允许重叠窗口，
   例如 'aaa' 的 (a,a) 计 2 次）。
3. 每轮合并频次最高的 pair；频次并列时按 (left_id, right_id) 字典序升序确定。
4. 新 token 的 id 按合并轮次顺序从 A 开始递增；merge 列表下标即 merge 优先级。
5. 每轮把选中 pair 在词序列中按"非重叠、从左到右"替换成新 token。

编码规则
--------
6. 先把 text 逐字符映射为初始 id（含未登录字符时抛 ValueError）。
7. 严格按训练得到的 merge 优先级逐轮应用：对 merges[0], merges[1], ... 依次把
   当前序列中该 pair 的所有非重叠出现替换成对应新 token —— 不是贪心最长匹配，
   也不是一趟扫描同时合并所有 pair。

边界
----
    num_merges < 0                       -> ValueError
    num_merges = 0                       -> 纯字符级编码
    可合并 pair 数少于 num_merges         -> 提前收敛，不报错
    text == ""                           -> []
    text 含训练语料未出现的字符            -> ValueError

要求
----
禁止使用 tiktoken / tokenizers / transformers 等现成分词器库，全部逻辑手写。
"""

from __future__ import annotations


def train_and_encode_bpe(corpus: list[str], num_merges: int, text: str) -> list[int]:
    """训练 BPE merge 表并按 merge 优先级严格编码 text，返回 token id 列表。"""
    raise NotImplementedError("T0-03: 请手写 BPE 训练 + 按 merge 优先级编码")
