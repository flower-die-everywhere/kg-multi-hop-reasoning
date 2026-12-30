# -*- coding: utf-8 -*-
"""遗传算法：优化 A*/MCTS 混合搜索的启发式权重。

个体编码为 [路径代价权重 w_g, 语义启发式权重 w_h, MCTS 探索系数, 检索权重]；
适应度取验证集查询的命中率。采用锦标赛选择、算术交叉、高斯变异与精英保留。
"""

import random

import config


def random_individual(rng):
    return [
        round(rng.uniform(0.2, 1.5), 3),   # w_g
        round(rng.uniform(0.2, 1.5), 3),   # w_h
        round(rng.uniform(0.5, 2.0), 3),   # explore
        round(rng.uniform(0.2, 1.5), 3),   # rag_weight
    ]


def decode(individual):
    return {
        "w_g": individual[0],
        "w_h": individual[1],
        "explore": individual[2],
        "rag_weight": individual[3],
    }


def _tournament(fitness, population, rng, k=config.GA_TOURNAMENT):
    contenders = rng.sample(range(len(population)), min(k, len(population)))
    best = max(contenders, key=lambda i: fitness[i])
    return population[best]


def crossover(a, b, rng):
    if rng.random() > config.GA_CROSSOVER:
        return a[:], b[:]
    alpha = rng.random()
    child_a = [alpha * x + (1 - alpha) * y for x, y in zip(a, b)]
    child_b = [alpha * y + (1 - alpha) * x for x, y in zip(a, b)]
    return child_a, child_b


def mutate(individual, rng):
    out = []
    for x in individual:
        if rng.random() < config.GA_MUTATION:
            x += rng.gauss(0, 0.15)
        out.append(round(max(0.05, min(2.0, x)), 3))
    return out


def optimize(fitness_fn, seed=config.RANDOM_SEED):
    """进化若干代，返回最优权重字典与每代最优适应度记录。"""
    rng = random.Random(seed)
    population = [random_individual(rng) for _ in range(config.GA_POPULATION)]
    history = []

    for _ in range(config.GA_GENERATIONS):
        fitness = [fitness_fn(decode(ind)) for ind in population]
        elite_idx = sorted(range(len(population)), key=lambda i: fitness[i],
                           reverse=True)[:config.GA_ELITE]
        history.append(max(fitness))

        next_pop = [population[i][:] for i in elite_idx]
        while len(next_pop) < config.GA_POPULATION:
            a = _tournament(fitness, population, rng)
            b = _tournament(fitness, population, rng)
            ca, cb = crossover(a, b, rng)
            next_pop.append(mutate(ca, rng))
            if len(next_pop) < config.GA_POPULATION:
                next_pop.append(mutate(cb, rng))
        population = next_pop

    fitness = [fitness_fn(decode(ind)) for ind in population]
    best = population[max(range(len(population)), key=lambda i: fitness[i])]
    return decode(best), history
