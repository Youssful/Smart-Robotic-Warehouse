import heapq
import random
import time
from typing import Any, Dict, List, Optional, Tuple


# ------------------------------------------------------------------------------
# 1. Initial Population
# ------------------------------------------------------------------------------
def create_initial_population(num_tasks: int, pop_size: int, rng: random.Random) -> List[List[int]]:
    """Create random permutations of task indices."""
    base = list(range(num_tasks))
    population: List[List[int]] = []
    for _ in range(pop_size):
        chrom = list(base)
        rng.shuffle(chrom)
        population.append(chrom)
    return population


# ------------------------------------------------------------------------------
# 2. Fitness Evaluation (using precomputed segment costs)
# ------------------------------------------------------------------------------
def evaluate_chromosome(
    chrom: List[int],
    start_idx: int,
    goal_idx: int,
    cost_matrix: List[List[float]],
    return_to_start: bool = True,
) -> float:
    """Compute total route cost for a task order: start -> task -> goal -> ... -> start."""
    if not chrom:
        if start_idx == goal_idx:
            return 0.0
        c1 = cost_matrix[start_idx][goal_idx]
        c2 = cost_matrix[goal_idx][start_idx] if return_to_start else 0.0
        return c1 + c2

    total = 0.0
    curr = start_idx

    for t_idx in chrom:
        to_task = cost_matrix[curr][t_idx]
        to_goal = cost_matrix[t_idx][goal_idx]
        if to_task == float("inf") or to_goal == float("inf"):
            return float("inf")
        total += to_task + to_goal
        curr = goal_idx

    if return_to_start and curr != start_idx:
        back_cost = cost_matrix[curr][start_idx]
        if back_cost == float("inf"):
            return float("inf")
        total += back_cost

    return total


# ------------------------------------------------------------------------------
# 3. Tournament Selection
# ------------------------------------------------------------------------------
def tournament_selection(
    population: List[List[int]],
    fitness_values: List[float],
    rng: random.Random,
    k: int = 3,
) -> List[int]:
    """Select one parent using tournament selection (lower cost is better)."""
    n = len(population)
    k = min(k, n)
    contenders = rng.sample(range(n), k)
    best_i = min(contenders, key=lambda idx: fitness_values[idx])
    return list(population[best_i])


# ------------------------------------------------------------------------------
# 4. Order Crossover (OX)
# ------------------------------------------------------------------------------
def order_crossover(
    parent1: List[int],
    parent2: List[int],
    rng: random.Random,
) -> Tuple[List[int], List[int]]:
    """Produce two valid permutation children using two-point order crossover."""
    size = len(parent1)
    if size < 2:
        return list(parent1), list(parent2)

    a, b = sorted(rng.sample(range(size), 2))

    def _make_child(p_main: List[int], p_other: List[int]) -> List[int]:
        child = [-1] * size
        child[a : b + 1] = p_main[a : b + 1]
        used = set(child[a : b + 1])
        rest = [gene for gene in p_other if gene not in used]
        pos = 0
        for i in range(size):
            if child[i] == -1:
                child[i] = rest[pos]
                pos += 1
        return child

    return _make_child(parent1, parent2), _make_child(parent2, parent1)


# ------------------------------------------------------------------------------
# 5. Swap Mutation
# ------------------------------------------------------------------------------
def swap_mutation(chrom: List[int], rng: random.Random, mutation_rate: float = 0.2) -> List[int]:
    """Swap two genes in the chromosome with probability mutation_rate."""
    mutated = list(chrom)
    if len(mutated) >= 2 and rng.random() < mutation_rate:
        i, j = rng.sample(range(len(mutated)), 2)
        mutated[i], mutated[j] = mutated[j], mutated[i]
    return mutated


# ==============================================================================
# SOLVER CLASS (Project Interface)
# ==============================================================================
class GaSolver:
    """Genetic Algorithm solver for multi-task warehouse pickup, delivery, and return."""

    def __init__(self, env: Any, max_iter: int = 100, seed: int = 42) -> None:
        self.env = env
        self.max_iter = max_iter
        self.seed = seed

    def _find_warehouse_segment_path(
        self,
        src: Tuple[int, int],
        dst: Tuple[int, int],
    ) -> Tuple[Optional[List[Tuple[int, int]]], float]:
        """Compute minimum-cost path and cost between two warehouse grid cells."""
        if not self.env.is_valid(src) or not self.env.is_valid(dst):
            return None, float("inf")
        if src == dst:
            return [src], 0.0

        pq: List[Tuple[float, Tuple[int, int]]] = [(0.0, src)]
        dist: Dict[Tuple[int, int], float] = {src: 0.0}
        parent: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {src: None}

        while pq:
            d_curr, u = heapq.heappop(pq)
            if d_curr > dist.get(u, float("inf")):
                continue
            if u == dst:
                break

            for v in self.env.get_neighbors(u):
                nd = d_curr + self.env.get_cost(v)
                if nd < dist.get(v, float("inf")):
                    dist[v] = nd
                    parent[v] = u
                    heapq.heappush(pq, (nd, v))

        if dst not in parent:
            return None, float("inf")

        path: List[Tuple[int, int]] = []
        curr: Optional[Tuple[int, int]] = dst
        while curr is not None:
            path.append(curr)
            curr = parent[curr]
        path.reverse()
        return path, dist[dst]

    def _build_full_path(
        self,
        order_indices: List[int],
        waypoints: List[Tuple[int, int]],
        start_idx: int,
        goal_idx: int,
        path_cache: Dict[Tuple[int, int], Optional[List[Tuple[int, int]]]],
        return_to_start: bool = True,
    ) -> Tuple[List[Tuple[int, int]], bool]:
        """Stitch grid paths for start -> tasks -> goal -> start."""
        steps_idx: List[int] = []
        if not order_indices:
            if start_idx != goal_idx:
                steps_idx.append(goal_idx)
            if return_to_start and (steps_idx[-1] if steps_idx else start_idx) != start_idx:
                steps_idx.append(start_idx)
            if not steps_idx:
                start_pos = waypoints[start_idx]
                return ([start_pos], True) if self.env.is_valid(start_pos) else ([], False)
        else:
            for t_idx in order_indices:
                steps_idx.append(t_idx)
                steps_idx.append(goal_idx)
            if return_to_start:
                steps_idx.append(start_idx)

        full_path: List[Tuple[int, int]] = []
        curr_idx = start_idx

        for nxt_idx in steps_idx:
            seg = path_cache.get((curr_idx, nxt_idx))
            if seg is None:
                return [], False
            if not full_path:
                full_path.extend(seg)
            else:
                if full_path[-1] != seg[0]:
                    return [], False
                full_path.extend(seg[1:])
            curr_idx = nxt_idx

        return full_path, len(full_path) > 0

    def solve(
        self,
        start: Tuple[int, int],
        goal: Tuple[int, int],
        tasks: List[Tuple[int, int]],
        pop_size: int = 30,
        mutation_rate: float = 0.2,
        return_to_start: bool = True,
    ) -> Dict[str, Any]:
        """Run GA to order tasks and return full route metrics dictionary."""
        t_start = time.perf_counter()
        rng = random.Random(self.seed)

        task_list = list(tasks)
        num_tasks = len(task_list)

        # Waypoints: [0..num_tasks-1] = tasks, num_tasks = start, num_tasks+1 = goal
        waypoints: List[Tuple[int, int]] = list(task_list)
        start_idx = len(waypoints)
        waypoints.append(start)
        goal_idx = len(waypoints)
        waypoints.append(goal)

        n_wp = len(waypoints)
        cost_matrix: List[List[float]] = [[float("inf")] * n_wp for _ in range(n_wp)]
        path_cache: Dict[Tuple[int, int], Optional[List[Tuple[int, int]]]] = {}

        for i in range(n_wp):
            for j in range(n_wp):
                seg, c = self._find_warehouse_segment_path(waypoints[i], waypoints[j])
                path_cache[(i, j)] = seg
                cost_matrix[i][j] = c

        history: List[float] = []

        if num_tasks == 0:
            best_chrom: List[int] = []
            best_cost = evaluate_chromosome(best_chrom, start_idx, goal_idx, cost_matrix, return_to_start)
            for _ in range(self.max_iter):
                history.append(best_cost)
        else:
            population = create_initial_population(num_tasks, pop_size, rng)
            fitness_vals = [
                evaluate_chromosome(ch, start_idx, goal_idx, cost_matrix, return_to_start)
                for ch in population
            ]

            best_i = min(range(pop_size), key=lambda idx: fitness_vals[idx])
            best_chrom = list(population[best_i])
            best_cost = fitness_vals[best_i]

            for _ in range(self.max_iter):
                history.append(best_cost)

                # Elitism: keep best chromosome
                next_pop: List[List[int]] = [list(best_chrom)]

                while len(next_pop) < pop_size:
                    p1 = tournament_selection(population, fitness_vals, rng, k=3)
                    p2 = tournament_selection(population, fitness_vals, rng, k=3)
                    c1, c2 = order_crossover(p1, p2, rng)
                    c1 = swap_mutation(c1, rng, mutation_rate)
                    c2 = swap_mutation(c2, rng, mutation_rate)

                    next_pop.append(c1)
                    if len(next_pop) < pop_size:
                        next_pop.append(c2)

                population = next_pop
                fitness_vals = [
                    evaluate_chromosome(ch, start_idx, goal_idx, cost_matrix, return_to_start)
                    for ch in population
                ]

                gen_best_i = min(range(pop_size), key=lambda idx: fitness_vals[idx])
                if fitness_vals[gen_best_i] < best_cost:
                    best_cost = fitness_vals[gen_best_i]
                    best_chrom = list(population[gen_best_i])

        full_path, valid = self._build_full_path(
            best_chrom, waypoints, start_idx, goal_idx, path_cache, return_to_start
        )
        if not valid or best_cost == float("inf"):
            return {
                "path": [],
                "history": history,
                "cost": float("inf"),
                "length": 0,
                "risk_hits": 0,
                "valid": False,
                "time": time.perf_counter() - t_start,
            }

        end_target = start if return_to_start else goal
        ev = self.env.evaluate_path(full_path, start, end_target)
        return {
            "path": full_path,
            "history": history,
            "cost": ev["cost"],
            "length": ev["length"],
            "risk_hits": ev["risk_hits"],
            "valid": ev["valid"],
            "time": time.perf_counter() - t_start,
        }