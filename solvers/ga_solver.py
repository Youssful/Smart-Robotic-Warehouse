import random
import time
from typing import Any, Dict, List, Optional, Tuple


class GASolver:
    """Grid-based Genetic Algorithm solver without Dijkstra."""

    def __init__(
        self,
        env: Any,
        max_iter: int = 100,
        seed: int = 42,
        pop_size: int = 25,
        mutation_rate: float = 0.25,
        tournament_k: int = 3,
        return_to_start: bool = True,
    ) -> None:
        self.env = env
        self.max_iter = max_iter
        self.seed = seed
        self.pop_size = pop_size
        self.mutation_rate = mutation_rate
        self.tournament_k = tournament_k
        self.return_to_start = return_to_start

    @staticmethod
    def _remove_loops(path: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        clean: List[Tuple[int, int]] = []
        pos_idx: Dict[Tuple[int, int], int] = {}
        for cell in path:
            if cell in pos_idx:
                idx = pos_idx[cell]
                for removed in clean[idx + 1 :]:
                    pos_idx.pop(removed, None)
                clean = clean[: idx + 1]
            else:
                pos_idx[cell] = len(clean)
                clean.append(cell)
        return clean

    def _path_cost(self, path: List[Tuple[int, int]]) -> float:
        return sum(self.env.get_cost(cell) for cell in path[1:])

    def _random_path(
        self,
        src: Tuple[int, int],
        dst: Tuple[int, int],
        rng: random.Random,
        avoid_risk: bool = False,
        noise: float = 6.0,
    ) -> Optional[List[Tuple[int, int]]]:
        """Generate a valid randomized path on the grid using noisy DFS backtracking."""
        if not self.env.is_valid(src) or not self.env.is_valid(dst):
            return None
        if src == dst:
            return [src]

        visited = {src}
        parent: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {src: None}
        stack = [src]

        while stack:
            cur = stack.pop()
            if cur == dst:
                path: List[Tuple[int, int]] = []
                node: Optional[Tuple[int, int]] = dst
                while node is not None:
                    path.append(node)
                    node = parent[node]
                path.reverse()
                return path

            nbrs = [v for v in self.env.get_neighbors(cur) if v not in visited]
            if not nbrs:
                continue

            scored = []
            for v in nbrs:
                dist = abs(v[0] - dst[0]) + abs(v[1] - dst[1])
                risk_pen = self.env.get_cost(v) if avoid_risk else 0.0
                score = dist + risk_pen + rng.uniform(0.0, noise)
                scored.append((score, v))

            scored.sort(key=lambda item: item[0], reverse=True)
            for _, v in scored:
                visited.add(v)
                parent[v] = cur
                stack.append(v)

        return None

    def _tournament_select(
        self,
        population: List[List[Tuple[int, int]]],
        fitness_vals: List[float],
        rng: random.Random,
    ) -> List[Tuple[int, int]]:
        k = min(self.tournament_k, len(population))
        contenders = rng.sample(range(len(population)), k)
        best_i = min(contenders, key=lambda idx: fitness_vals[idx])
        return list(population[best_i])

    def _crossover(
        self,
        p1: List[Tuple[int, int]],
        p2: List[Tuple[int, int]],
        rng: random.Random,
    ) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        """Splice two paths at a randomly chosen common interior cell."""
        if len(p1) < 3 or len(p2) < 3:
            return list(p1), list(p2)

        common = list(set(p1[1:-1]) & set(p2[1:-1]))
        if not common:
            return list(p1), list(p2)

        pivot = rng.choice(common)
        i1 = p1.index(pivot)
        i2 = p2.index(pivot)

        c1 = self._remove_loops(p1[:i1] + p2[i2:])
        c2 = self._remove_loops(p2[:i2] + p1[i1:])
        return c1, c2

    def _mutate(
        self,
        path: List[Tuple[int, int]],
        rng: random.Random,
    ) -> List[Tuple[int, int]]:
        """Regenerate a random sub-segment of the path to explore alternative routes."""
        if len(path) < 4 or rng.random() >= self.mutation_rate:
            return list(path)

        i, j = sorted(rng.sample(range(len(path)), 2))
        if j - i < 2:
            return list(path)

        sub = self._random_path(
            path[i],
            path[j],
            rng,
            avoid_risk=(rng.random() < 0.5),
            noise=rng.uniform(2.0, 10.0),
        )
        if sub is None:
            return list(path)

        return self._remove_loops(path[:i] + sub + path[j + 1 :])

    def _ga_path(
        self,
        src: Tuple[int, int],
        dst: Tuple[int, int],
        rng: random.Random,
    ) -> Tuple[Optional[List[Tuple[int, int]]], List[float]]:
        if src == dst:
            return [src], [0.0] * self.max_iter

        population: List[List[Tuple[int, int]]] = []
        for idx in range(self.pop_size):
            p = self._random_path(
                src,
                dst,
                rng,
                avoid_risk=(idx % 2 == 0),
                noise=rng.uniform(3.0, 12.0),
            )
            if p is not None:
                population.append(p)

        if not population:
            return None, []

        fitness_vals = [self._path_cost(p) for p in population]
        best_i = min(range(len(population)), key=lambda i: fitness_vals[i])
        best_path = list(population[best_i])
        best_cost = fitness_vals[best_i]

        leg_history: List[float] = []

        for _ in range(self.max_iter):
            next_pop: List[List[Tuple[int, int]]] = [list(best_path)]

            while len(next_pop) < self.pop_size:
                p1 = self._tournament_select(population, fitness_vals, rng)
                p2 = self._tournament_select(population, fitness_vals, rng)
                c1, c2 = self._crossover(p1, p2, rng)
                c1 = self._mutate(c1, rng)
                c2 = self._mutate(c2, rng)

                next_pop.append(c1)
                if len(next_pop) < self.pop_size:
                    next_pop.append(c2)

            population = next_pop
            fitness_vals = [self._path_cost(p) for p in population]

            gen_best_i = min(range(len(population)), key=lambda i: fitness_vals[i])
            if fitness_vals[gen_best_i] < best_cost:
                best_cost = fitness_vals[gen_best_i]
                best_path = list(population[gen_best_i])

            leg_history.append(best_cost)

        return best_path, leg_history

    def solve(
        self,
        start: Tuple[int, int],
        goal: Tuple[int, int],
        tasks: List[Tuple[int, int]],
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        rng = random.Random(self.seed)
        start = tuple(start)
        goal = tuple(goal)
        remaining = [tuple(t) for t in tasks]

        legs: List[Tuple[Tuple[int, int], Tuple[int, int], bool]] = []
        cur = start
        while remaining:
            nxt_task = min(remaining, key=lambda t: abs(cur[0] - t[0]) + abs(cur[1] - t[1]))
            legs.append((cur, nxt_task, True))
            legs.append((nxt_task, goal, False))
            remaining.remove(nxt_task)
            cur = goal
        if self.return_to_start:
            legs.append((cur, start, False))

        full_path: List[Tuple[int, int]] = [start]
        pickup_steps: Dict[Tuple[int, int], int] = {}
        leg_histories: List[List[float]] = []

        for a, b, is_pickup in legs:
            seg, leg_hist = self._ga_path(a, b, rng)
            if seg is None:
                return {
                    "path": [],
                    "history": [],
                    "cost": float("inf"),
                    "length": 0,
                    "risk_hits": 0,
                    "valid": False,
                    "time": time.perf_counter() - t0,
                    "pickup_steps": {},
                }
            full_path.extend(seg[1:])
            if is_pickup:
                pickup_steps[b] = len(full_path) - 1
            leg_histories.append(leg_hist)

        history = (
            [sum(h[i] for h in leg_histories) for i in range(self.max_iter)]
            if leg_histories
            else [0.0] * self.max_iter
        )
        end_target = start if self.return_to_start else goal
        ev = self.env.evaluate_path(full_path, start, end_target)

        return {
            "path": full_path,
            "history": history,
            "cost": ev["cost"],
            "length": ev["length"],
            "risk_hits": ev["risk_hits"],
            "valid": ev["valid"],
            "time": time.perf_counter() - t0,
            "pickup_steps": pickup_steps,
        }
