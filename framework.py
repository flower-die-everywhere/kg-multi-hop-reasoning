# -*- coding: utf-8 -*-
"""推理框架主流程：搜索—优化—校准—校验串联。

开关用于消融实验：
  - use_genetic：是否启用遗传算法优化启发式权重；
  - use_rag：是否启用检索增强证据校验；
  - mcts_only：是否仅使用纯 MCTS 作为基线搜索。
"""

import time

import config
import genetic
import rag_check
import search
from evaluate import evaluate


def _predict_one(kg, store, head, relation, weights, use_rag, mcts_only):
    if mcts_only:
        candidates, nodes = search.mcts_search(
            kg, store, head, relation, weights, seed=config.RANDOM_SEED)
        ranked = sorted(candidates.items(), key=lambda x: x[1], reverse=True)
    else:
        ranked, nodes = search.hybrid_search(
            kg, store, head, relation, weights, seed=config.RANDOM_SEED)

    if use_rag:
        evidence = rag_check.build_evidence_pool(kg, store, head, relation)
        scored = []
        for tail, score in ranked:
            _, consistency = rag_check.is_supported(
                store, head, relation, tail, evidence)
            # 证据一致性加权重排：低支撑候选降权而非删除，避免误删正确结论
            scored.append((tail, score * (0.7 + 0.3 * consistency)))
        ranked = sorted(scored, key=lambda x: x[1], reverse=True)
    return [t for t, _ in ranked], nodes


def run_pipeline(kg, store, samples, weights=None,
                 use_genetic=False, use_rag=True, mcts_only=False, verbose=False):
    """跑完整评估，返回 evaluate 指标字典。"""
    store.calibrate()

    if weights is None:
        weights = {"w_g": 1.0, "w_h": 1.0, "explore": 1.414, "rag_weight": 1.0}

    if use_genetic:
        def fitness(w):
            hits = 0
            for h, r, t in samples[:len(samples) // 3]:
                pred, _ = _predict_one(kg, store, h, r, w, use_rag, mcts_only)
                if pred and pred[0] == t:
                    hits += 1
            return hits / max(1, len(samples) // 3)

        weights, history = genetic.optimize(fitness, seed=config.RANDOM_SEED)
        if verbose:
            print("[genetic] 各代最优适应度：", history)

    t0 = time.perf_counter()
    predictions, total_nodes = [], 0
    for h, r, t in samples:
        pred, nodes = _predict_one(kg, store, h, r, weights, use_rag, mcts_only)
        predictions.append(pred)
        total_nodes += nodes
    elapsed_ms = (time.perf_counter() - t0) * 1000

    return evaluate(predictions, samples, elapsed_ms, total_nodes)
