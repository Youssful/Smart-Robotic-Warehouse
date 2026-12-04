import random
import time


class ACOSolver:

    def __init__(self, env, max_iter=100, seed=42, n_ants=20, alpha=1.0, beta=3.0, rho=0.1, q=100.0, capacity=1, return_to_start=True, lookahead=True):
        self.env = env
        self.max_iter = max_iter
        self.seed = seed
        self.n_ants = n_ants
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.q = q
        self.capacity = capacity
        self.return_to_start = return_to_start
        self.lookahead = lookahead

    @staticmethod
    def _remove_loops(path):
        clean = []
        pos_idx = {}
        for cell in path:
            if cell in pos_idx:
                idx = pos_idx[cell]
                for removed in clean[idx + 1:]:
                    pos_idx.pop(removed, None)
                clean = clean[:idx + 1]
            else:
                pos_idx[cell] = len(clean)
                clean.append(cell)
        return clean

    def _aco_path(self, src, dst, rng):
        rows, cols = self.env.rows, self.env.cols
        tau = [[1.0] * cols for _ in range(rows)]
        max_steps = rows * cols

        best_path = None
        best_cost = float('inf')
        leg_history = []

        for _ in range(self.max_iter):
            solutions = []
            for _ in range(self.n_ants):
                cur = src
                path = [src]
                visited = {src}

                for _ in range(max_steps):
                    if cur == dst:
                        break
                    nbrs = self.env.get_neighbors(cur)
                    if not nbrs:
                        break
                    candidates = [v for v in nbrs if v not in visited] or nbrs
                    weights = []
                    for v in candidates:
                        dist = abs(v[0] - dst[0]) + abs(v[1] - dst[1]) + 1.0
                        eta = 1.0 / (dist * self.env.get_cost(v))
                        weights.append((tau[v[0]][v[1]] ** self.alpha) * (eta ** self.beta))
                    nxt = rng.choices(candidates, weights=weights)[0]
                    path.append(nxt)
                    visited.add(nxt)
                    cur = nxt

                if cur == dst:
                    clean = self._remove_loops(path)
                    cost = sum(self.env.get_cost(p) for p in clean[1:])
                    solutions.append((clean, cost))

            for r in range(rows):
                for c in range(cols):
                    tau[r][c] *= (1.0 - self.rho)

            for path, cost in solutions:
                dep = self.q / cost if cost > 0 else self.q
                for r, c in path[1:]:
                    tau[r][c] += dep

            if solutions:
                it_path, it_cost = min(solutions, key=lambda s: s[1])
                if it_cost < best_cost:
                    best_path, best_cost = it_path, it_cost

            if best_path is not None:
                dep = self.q / best_cost if best_cost > 0 else self.q
                for r, c in best_path[1:]:
                    tau[r][c] += dep

            leg_history.append(best_cost)

        return best_path, leg_history

    def solve(self, start, goal, tasks):
        t0 = time.perf_counter()
        rng = random.Random(self.seed)
        start = tuple(start)
        goal = tuple(goal)
        remaining = [tuple(t) for t in tasks]

        legs = []
        cur = start
        while remaining:
            nxt_task = min(remaining, key=lambda t: abs(cur[0] - t[0]) + abs(cur[1] - t[1]))
            legs.append((cur, nxt_task, True))
            legs.append((nxt_task, goal, False))
            remaining.remove(nxt_task)
            cur = goal
        if self.return_to_start:
            legs.append((cur, start, False))

        full_path = [start]
        pickup_steps = {}
        leg_histories = []

        for a, b, is_pickup in legs:
            seg, leg_hist = self._aco_path(a, b, rng)
            if seg is None:
                return {
                    'path': [],
                    'history': [],
                    'cost': float('inf'),
                    'length': 0,
                    'risk_hits': 0,
                    'valid': False,
                    'time': time.perf_counter() - t0,
                    'pickup_steps': {},
                }
            full_path.extend(seg[1:])
            if is_pickup:
                pickup_steps[b] = len(full_path) - 1
            leg_histories.append(leg_hist)

        history = [sum(h[i] for h in leg_histories) for i in range(self.max_iter)]
        end_target = start if self.return_to_start else goal
        ev = self.env.evaluate_path(full_path, start, end_target)

        return {
            'path': full_path,
            'history': history,
            'cost': ev['cost'],
            'length': ev['length'],
            'risk_hits': ev['risk_hits'],
            'valid': ev['valid'],
            'time': time.perf_counter() - t0,
            'pickup_steps': pickup_steps,
        }