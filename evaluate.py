# -*- coding: utf-8 -*-
"""评估指标：Hits@1/5、Recall（候选召回率）、扩展节点数与候选集规模。

说明：
  - 不输出绝对耗时：耗时与硬件相关，不同机器复跑不可比，仅在 framework 内部计时，
    不写入结果表；
  - 不报告 Hits@10：合成图谱候选空间有限，该指标趋于饱和、不区分方法；
  - Recall（候选召回率）：真实尾实体是否被搜索候选覆盖（不看排名），用于衡量
    搜索的路径覆盖能力；
  - 合成图谱与随机嵌入下排序区分度有限，平均排名类指标不纳入主输出，
    主口径为 Hits@1、Hits@5、Recall 与搜索代价指标（节点数、候选规模）。
"""

import config


def _rank_of(pred_tails, truth):
    """真实尾实体在预测列表中的 1-based 排名；未命中记为无穷大。"""
    for i, t in enumerate(pred_tails):
        if t == truth:
            return i + 1
    return float("inf")


def evaluate(prediction, truth_pairs, elapsed_ms, nodes):
    """prediction: list[list[tail]]，与 truth_pairs 等长。

    truth_pairs: list[(head, relation, tail)]。elapsed_ms 仅内部计时，不入结果。
    """
    n = len(truth_pairs)
    hits = {k: 0 for k in config.TOPK_LIST}
    recall = 0
    candidate_size = 0

    for pred, (_, _, truth) in zip(prediction, truth_pairs):
        rank = _rank_of(pred, truth)
        candidate_size += len(pred)
        if truth in pred:
            recall += 1
        for k in config.TOPK_LIST:
            if rank <= k:
                hits[k] += 1

    return {
        "Hits@1": round(hits[1] / n, 4),
        "Hits@5": round(hits[5] / n, 4),
        "Recall": round(recall / n, 4),
        "avg_nodes": round(nodes / n, 1),
        "avg_candidates": round(candidate_size / n, 1),
        "n_query": n,
    }
