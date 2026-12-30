# -*- coding: utf-8 -*-
"""A* 启发式搜索与蒙特卡洛树搜索（MCTS），支持 MAX_HOPS 内的多跳扩展。

两类方法互补：A* 依托语义启发式优先扩展高价值邻居，收敛快、路径可解释；
MCTS 通过 UCT 平衡探索与利用，在更广的邻居空间内采样，弥补单一贪心启发式
覆盖不足的问题。两者产生的候选路径合并后进入检索校验环节。

多跳实现要点：
  - 沿出边在 MAX_HOPS 深度内逐层扩展；
  - 用当前路径 path 与已访问集合 visited 做环路检测，避免重复成环；
  - 候选包含一跳与二跳到达的实体，并保留到达路径，便于输出可读证据链。
"""

import heapq

import config


def _heur(store, node, relation):
    """节点到查询关系的语义启发式分。"""
    return store.relation_match(node, relation)


def astar_search(kg, store, head, relation, weights, seed=None):
    """A* 多跳搜索，返回候选 {尾实体: 得分} 与扩展节点数。

    综合分值 = w_g * 路径代价 + w_h * 语义启发式；优先队列按综合分优先扩展。
    """
    w_g = weights.get("w_g", 1.0)
    w_h = weights.get("w_h", 1.0)

    candidates, expanded = {}, 0
    visited = {head}
    # 优先队列：(-综合分, 路径, 当前节点)
    open_heap = [(-w_h * _heur(store, head, relation), [head], head)]

    while open_heap:
        neg_score, path, node = heapq.heappop(open_heap)
        score = -neg_score
        if len(path) - 1 >= config.MAX_HOPS:
            continue
        for _, tail in kg.neighbors(node):
            expanded += 1
            if tail in path:  # 环路检测
                continue
            h = _heur(store, tail, relation)
            cand = score + w_g * len(path) + w_h * h
            candidates[tail] = max(candidates.get(tail, -1e9), cand)
            if tail not in visited:
                visited.add(tail)
                heapq.heappush(open_heap, (-cand, path + [tail], tail))

    return candidates, expanded


def mcts_search(kg, store, head, relation, weights, seed=None):
    """MCTS 多跳采样：沿 UCT 选择向下扩展到最大深度，回传命中奖励。

    返回候选 {尾实体: 平均价值} 与扩展节点数。
    """
    explore = weights.get("explore", config.MCTS_EXPLORE)
    visit, value = {}, {}
    expanded = 0

    for _ in range(config.MCTS_SIMULATIONS):
        node, path = head, [head]
        # 选择阶段：逐层向下扩展，直到最大深度或无邻居
        for _ in range(config.MAX_HOPS):
            neighbors = [t for _, t in kg.neighbors(node) if t not in path]
            if not neighbors:
                break
            expanded += len(neighbors)
            n_parent = visit.get(node, 0)
            best_tail, best_val = None, -1e9
            for t in neighbors:
                n = visit.get(t, 0)
                uct = 1e9 if n == 0 else value[t] / n + explore * (n_parent ** 0.5) / (1 + n)
                if uct > best_val:
                    best_val, best_tail = uct, t
            node = best_tail
            path.append(node)

        reward = _heur(store, node, relation)
        for t in path:
            visit[t] = visit.get(t, 0) + 1
            value[t] = value.get(t, 0.0) + reward

    candidates = {t: value[t] / visit[t] for t in visit}
    return candidates, expanded


def hybrid_search(kg, store, head, relation, weights, seed=None):
    """合并 A* 与 MCTS 候选，返回按融合分排序的 [(尾实体, 得分), ...] 与节点数。"""
    a_cand, a_nodes = astar_search(kg, store, head, relation, weights, seed)
    m_cand, m_nodes = mcts_search(kg, store, head, relation, weights, seed)

    merged = dict(a_cand)
    for tail, score in m_cand.items():
        merged[tail] = max(merged.get(tail, -1e9), score)
    ranked = sorted(merged.items(), key=lambda x: x[1], reverse=True)
    return ranked, a_nodes + m_nodes
