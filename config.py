# -*- coding: utf-8 -*-
"""全局配置：图谱规模、搜索、遗传算法与检索校验超参数。

所有实验使用固定随机种子，保证离线消融结果可复现。
"""

RANDOM_SEED = 20261227

# 嵌入与图谱
EMBED_DIM = 32
MAX_HOPS = 2            # 单条推理路径允许的最大跳数
ENTITY_COUNT = 80       # 合成图谱实体数
RELATION_COUNT = 5      # 合成图谱关系数

# A* / MCTS 混合搜索
ASTAR_TOP_K = 5
MCTS_SIMULATIONS = 12
MCTS_EXPLORE = 1.414    # UCT 探索系数 sqrt(2)

# 遗传算法
GA_POPULATION = 10
GA_GENERATIONS = 10
GA_ELITE = 2
GA_CROSSOVER = 0.8
GA_MUTATION = 0.15
GA_TOURNAMENT = 3

# 检索增强与幻觉校验
RETRIEVE_TOP_K = 5
EVIDENCE_HOPS = 1       # 证据池取查询实体一跳子图
SUPPORT_THRESHOLD = 0.22

# 评估
TOPK_LIST = (1, 5)
