# -*- coding: utf-8 -*-
"""知识图谱结构与合成基准图谱生成。

图谱以三元组 (头实体, 关系, 尾实体) 存储；邻接表同时维护出边与入边。
离线演示与消融使用确定性合成图谱，便于复现；接入 FB15k-237 / WN18RR 时
可在 load_triples 处替换为真实三元组文件。
"""

import random
from collections import defaultdict

import config


class KnowledgeGraph:
    """有向异质图：实体—关系—尾实体。"""

    def __init__(self):
        self.triples = []
        self.out_adj = defaultdict(list)   # head -> [(relation, tail)]
        self.in_adj = defaultdict(list)    # tail -> [(relation, head)]
        self.entities = set()
        self.relations = set()
        self.relation_tails = defaultdict(dict)  # head -> {relation: [tail]}
        self.multi_hop_chains = []  # 两跳链查询 (head, relation, 目标尾实体)

    def add_triple(self, head, relation, tail):
        self.triples.append((head, relation, tail))
        self.out_adj[head].append((relation, tail))
        self.in_adj[tail].append((relation, head))
        self.entities.add(head)
        self.entities.add(tail)
        self.relations.add(relation)
        self.relation_tails[head].setdefault(relation, []).append(tail)

    def neighbors(self, entity):
        return self.out_adj.get(entity, [])

    def neighbors_by_relation(self, head, relation):
        return self.relation_tails.get(head, {}).get(relation, [])

    def subgraph_entities(self, seed, hops=config.EVIDENCE_HOPS):
        """取从 seed 出发 k 跳内可达实体，用于构建证据池。"""
        seen = {seed}
        frontier = [seed]
        for _ in range(hops):
            nxt = []
            for node in frontier:
                for _, tail in self.out_adj.get(node, []):
                    if tail not in seen:
                        seen.add(tail)
                        nxt.append(tail)
            frontier = nxt
        return seen


def build_synthetic_graph(seed=config.RANDOM_SEED):
    """生成确定性合成图谱。

    构造两类可推理连接：
      1) 直接边：头实体—关系—尾实体；
      2) 两跳链：头实体 —关系a— 中间实体 —关系b— 尾实体。
    查询样本同时包含直接关系查询与两跳链查询，用于评估多跳排序能力。
    """
    rng = random.Random(seed)
    kg = KnowledgeGraph()

    n_ent = config.ENTITY_COUNT
    n_rel = config.RELATION_COUNT
    entities = list(range(n_ent))
    relations = list(range(n_rel))

    # 保证每个实体在每个关系上至少有一条出边，避免查询悬空
    for h in entities:
        for r in relations:
            t = rng.choice([e for e in entities if e != h])
            kg.add_triple(h, r, t)

    # 追加两跳链：h --r1--> mid --r2--> tail
    for _ in range(n_ent):
        h = rng.choice(entities)
        mid = rng.choice([e for e in entities if e != h])
        tail = rng.choice([e for e in entities if e not in (h, mid)])
        r1, r2 = rng.sample(relations, 2)
        kg.add_triple(h, r1, mid)
        kg.add_triple(mid, r2, tail)
        kg.multi_hop_chains.append((h, r2, tail))

    return kg


def build_query_samples(kg, seed=config.RANDOM_SEED, per_relation=3):
    """从图谱生成评估查询：(头实体, 关系, 真实尾实体) 列表。

    包含直接边查询与两跳链查询；两跳链的目标尾实体需经 MAX_HOPS 内多跳扩展到达。
    """
    rng = random.Random(seed + 1)
    seen = set()
    samples = []
    for h, rel_map in kg.relation_tails.items():
        for r, tails in rel_map.items():
            for t in tails[:per_relation]:
                if (h, r, t) not in seen:
                    seen.add((h, r, t))
                    samples.append((h, r, t))
    for chain in kg.multi_hop_chains:
        if chain not in seen:
            seen.add(chain)
            samples.append(chain)
    rng.shuffle(samples)
    return samples
