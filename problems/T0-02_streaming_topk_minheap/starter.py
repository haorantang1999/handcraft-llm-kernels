"""T0-02 · 手写最小堆实现流式 Top-K Token 筛选 —— 空白手撕模板。

请在完全不使用 AI 补全的情况下完成实现。只允许修改本文件。

函数契约
--------
    streaming_topk(scores, token_ids, k) -> list[tuple[float, int]]

    输入:
        scores:    list[float]，长度 V，每个元素是一个候选 token 的分数（logit）
        token_ids: list[int]，长度 V，与 scores 逐位对应；不要求有序
        k:         int，保留前 k 个

    输出:
        list[tuple[float, int]]，长度 = min(k, V)，元素为 (score, token_id)
        排序规则：score 严格降序；score 并列时 token_id 严格升序（确定性 tie-break）

    边界:
        k <= 0 或 V == 0 -> 返回 []
        k > V           -> 返回全部 V 个元素（仍按上述规则排序）
        len(scores) != len(token_ids) -> 抛 ValueError

要求
----
1. 必须手写最小堆（sift_up / sift_down / push / replace / pop 全部自己实现），
   以 O(V·log K) 流式筛选、O(K) 额外空间完成，而不是先全量排序。
2. 禁止使用 heapq / sorted / list.sort / torch.topk / np.argpartition 等现成实现。
3. 堆顶必须是"当前 Top-K 里最差的那个候选"；比较时必须同时看左右两个子节点。
4. 分数并列时必须用 token_id 做二级比较，保证输出是输入的确定性函数。
5. 返回的列表中每个元素必须是 Python 原生 (float, int) 二元组。
"""

from __future__ import annotations


def streaming_topk(
    scores: list[float],
    token_ids: list[int],
    k: int,
) -> list[tuple[float, int]]:
    """流式 Top-K：返回按 (score 降序, token_id 升序) 排列的 [(score, token_id)]。"""
    raise NotImplementedError("T0-02: 请手写 streaming_topk（最小堆 + 流式筛选）")
