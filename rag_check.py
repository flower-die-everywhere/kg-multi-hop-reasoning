# -*- coding: utf-8 -*-
"""检索增强与证据一致性校验（幻觉抑制）。

概念界定：
  - 证据池不等于候选推理路径。证据池由查询实体出发的 k 跳子图内三元组构成，
    用于检验某条候选结论是否有结构化证据支撑；候选路径则由 A*/MCTS 在图上
    搜索得到。
  - 幻觉指缺乏证据支撑、与图谱已知事实不一致的错误结论。校验环节计算候选
    结论与证据三元组的语义一致性，低于阈值即判为低支撑并过滤。
"""

import config


def build_evidence_pool(kg, store, head, relation, top_k=config.RETRIEVE_TOP_K):
    """从查询实体 k 跳子图中检索与查询最相关的 top-k 三元组证据。"""
    scope = kg.subgraph_entities(head, hops=config.EVIDENCE_HOPS)
    evidence = []
    for e in scope:
        for rel, tail in kg.neighbors(e):
            score = 0.5 * store.semantic_score(e, relation) + 0.5 * store.semantic_score(tail, relation)
            evidence.append(((e, rel, tail), score))
    evidence.sort(key=lambda x: x[1], reverse=True)
    return evidence[:top_k]


def consistency(store, head, relation, tail, evidence):
    """查询结论 (head, relation, tail) 与证据集合的平均语义一致性。

    以候选尾实体与关系的语义匹配为主信号，辅以与证据尾实体的相似度。
    """
    if not evidence:
        return 0.0
    scores = []
    for (_, rel, t), _ in evidence:
        scores.append(0.6 * store.relation_match(tail, relation) +
                      0.4 * store.semantic_score(tail, t))
    return sum(scores) / len(scores)


def is_supported(store, head, relation, tail, evidence,
                threshold=config.SUPPORT_THRESHOLD):
    """返回 (是否有支撑, 一致性分数)。一致性低于阈值判为低支撑结论。"""
    score = consistency(store, head, relation, tail, evidence)
    return score >= threshold, score
