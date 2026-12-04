import heapq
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

    def _dijkstra(self, src):
        dist = {src: 0.0}
        parent = {src: None}
        heap = [(0.0, src)]
        while heap:
            d, u = heapq.heappop(heap)
            if d > dist[u]:
                continue
            for v in self.env.get_neighbors(u):
                nd = d + self.env.get_cost(v)
                if nd < dist.get(v, float('inf')):
                    dist[v] = nd
                    parent[v] = u
                    heapq.heappush(heap, (nd, v))
        return (dist, parent)

    @staticmethod
    def _rebuild(parent, dst):
        path = []
        while dst is not None:
            path.append(dst)
            dst = parent[dst]
        return path[::-1]

    def solve(self, start, goal, tasks):
        t0 = time.perf_counter()
        rng = random.Random(self.seed)
        tasks = [tuple(t) for t in tasks]
        n = len(tasks)
        pts = [tuple(start)] + tasks + [tuple(goal)]
        G = n + 1
        trees = [self._dijkstra(p) for p in pts]
        D = [[trees[i][0].get(pts[j], float('inf')) for j in range(len(pts))] for i in range(len(pts))]
        for j in range(1, n + 1):
            if D[0][j] == float('inf') or D[j][G] == float('inf'):
                raise ValueError(f'Package {pts[j]} is not reachable from start/goal (blocked by shelves)')
        m = len(pts)
        tau = [[1.0] * m for _ in range(m)]

        def heur_dist(i, j):
            d = D[i][j]
            if self.lookahead and self.capacity == 1 and (1 <= j <= n):
                d += D[j][G]
            return d
        eta = [[1.0 / heur_dist(i, j) if i != j and 0 < D[i][j] < float('inf') else 0.0 for j in range(m)] for i in range(m)]

        def construct():
            cur, load = (0, 0)
            left = set(range(1, n + 1))
            seq = [0]
            cost = 0.0
            while left or load > 0:
                options = []
                if left and load < self.capacity:
                    options += list(left)
                if load > 0:
                    options.append(G)
                weights = [tau[cur][j] ** self.alpha * eta[cur][j] ** self.beta if eta[cur][j] > 0 else 1e-12 for j in options]
                nxt = rng.choices(options, weights=weights)[0]
                cost += D[cur][nxt]
                seq.append(nxt)
                if nxt == G:
                    load = 0
                else:
                    left.discard(nxt)
                    load += 1
                cur = nxt
            if self.return_to_start:
                cost += D[cur][0]
                seq.append(0)
            return (seq, cost)
        best_seq, best_cost = (None, float('inf'))
        history = []
        for _ in range(self.max_iter):
            solutions = [construct() for _ in range(self.n_ants)]
            for i in range(m):
                for j in range(m):
                    tau[i][j] *= 1 - self.rho
            for seq, cost in solutions:
                dep = self.q / cost if cost > 0 else self.q
                for a, b in zip(seq, seq[1:]):
                    tau[a][b] += dep
            it_seq, it_cost = min(solutions, key=lambda s: s[1])
            if it_cost < best_cost:
                best_seq, best_cost = (it_seq, it_cost)
            dep = self.q / best_cost if best_cost > 0 else self.q
            for a, b in zip(best_seq, best_seq[1:]):
                tau[a][b] += dep
            history.append(best_cost)
        full_path = [pts[0]]
        for a, b in zip(best_seq, best_seq[1:]):
            seg = self._rebuild(trees[a][1], pts[b])
            full_path.extend(seg[1:])
        ev = self.env.evaluate_path(full_path, full_path[0], full_path[-1])
        return {'path': full_path, 'history': history, 'cost': ev['cost'], 'length': ev['length'], 'risk_hits': ev['risk_hits'], 'valid': ev['valid'], 'time': time.perf_counter() - t0, 'order': [pts[i] for i in best_seq]}