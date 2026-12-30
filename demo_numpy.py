# -*- coding: utf-8 -*-
"""离线演示：构造合成知识图谱，跑通搜索—优化—校准—校验闭环并打印指标。

仅依赖 NumPy 与 NetworkX；运行：python demo_numpy.py
"""

import config
from kg import build_synthetic_graph, build_query_samples
from embeddings import EmbeddingStore
from framework import run_pipeline


def main():
    kg = build_synthetic_graph()
    store = EmbeddingStore(kg.entities, kg.relations, seed=config.RANDOM_SEED)
    store.count_entity_freq(kg.triples)
    store.align_with_triples(kg.triples)
    samples = build_query_samples(kg)

    print(f"实体数：{len(kg.entities)}，关系数：{len(kg.relations)}，查询数：{len(samples)}")
    metrics = run_pipeline(kg, store, samples, use_genetic=True, use_rag=True)
    print("本文混合框架离线指标：")
    for k, v in metrics.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
