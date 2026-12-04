import time
import numpy as np


class PSOSolver:
    def __init__(self, env, max_iter=15, seed=42):
        self.env = env
        self.max_iter = max_iter
        self.seed = seed

    @staticmethod
    def _remove_loops(path):
        clean = []
        pos_idx = {}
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

    def fitness(self, position, goal, grid, visit_counts):
        r = int(np.round(position[0]))
        c = int(np.round(position[1]))
        if r < 0 or r >= self.env.rows or c < 0 or c >= self.env.cols or grid[r, c] == 1:
            return 10000.0

        dist = abs(r - goal[0]) + abs(c - goal[1])
        penalty = 0.0

        if grid[r, c] == 2:
            penalty += self.env.get_cost((r, c)) - 1.0

        visits = visit_counts.get((r, c), 0)
        if visits > 0:
            penalty += 6.0 * visits

        return dist + penalty

    def next_step(self, current_position, goal, grid, visit_counts):
        particles = 10
        dimensions = 2
        w, c1, c2 = 0.5, 1.5, 1.5

        r, c = current_position
        min_bounds = np.array([max(0.0, r - 2.5), max(0.0, c - 2.5)])
        max_bounds = np.array(
            [min(self.env.rows - 1.0, r + 2.5), min(self.env.cols - 1.0, c + 2.5)]
        )

        positions = np.array(current_position, dtype=float) + np.random.uniform(
            -1.5, 1.5, (particles, dimensions)
        )
        positions = np.clip(positions, min_bounds, max_bounds)
        velocities = np.random.uniform(-0.5, 0.5, (particles, dimensions))

        pbest = positions.copy()
        pbest_fitness = np.array(
            [self.fitness(p, goal, grid, visit_counts) for p in positions]
        )
        gbest = pbest[np.argmin(pbest_fitness)].copy()

        for _ in range(10):
            for i in range(particles):
                r1, r2 = np.random.rand(), np.random.rand()
                velocities[i] = (
                    w * velocities[i]
                    + c1 * r1 * (pbest[i] - positions[i])
                    + c2 * r2 * (gbest - positions[i])
                )
                positions[i] = np.clip(positions[i] + velocities[i], min_bounds, max_bounds)

                fit = self.fitness(positions[i], goal, grid, visit_counts)
                if fit < pbest_fitness[i]:
                    pbest[i] = positions[i].copy()
                    pbest_fitness[i] = fit

            gbest = pbest[np.argmin(pbest_fitness)].copy()

        valid_neighbors = self.env.get_neighbors(current_position)
        best_neighbor = min(
            valid_neighbors,
            key=lambda n: (n[0] - gbest[0]) ** 2
            + (n[1] - gbest[1]) ** 2
            + (self.env.get_cost(n) - 1.0) * 3.0
            + 15.0 * visit_counts.get(n, 0),
        )
        return best_neighbor

    def find_path(self, start, goal, grid):
        current = start
        path = [current]
        visit_counts = {current: 1}
        max_steps = max(150, self.env.rows * self.env.cols)

        for _ in range(max_steps):
            if current == goal:
                break
            step = self.next_step(current, goal, grid, visit_counts)
            path.append(step)
            visit_counts[step] = visit_counts.get(step, 0) + 1
            current = step

        if current == goal:
            return self._remove_loops(path)
        return path

    def calculate_cost(self, path, grid):
        cost = 0.0
        for r, c in path[1:]:
            cost += self.env.get_cost((r, c))
        return cost

    def find_best_path(self, start, goal, grid):
        best_path = None
        best_cost = float("inf")
        last_path = [start]
        leg_history = []

        for _ in range(self.max_iter):
            temp_path = self.find_path(start, goal, grid)
            last_path = temp_path
            if temp_path[-1] == goal:
                cost = self.calculate_cost(temp_path, grid)
                if cost < best_cost:
                    best_cost = cost
                    best_path = temp_path
            leg_history.append(best_cost)

        return (best_path if best_path is not None else last_path), leg_history

    def solve(self, start, goal, tasks):
        t0 = time.perf_counter()
        np.random.seed(self.seed)

        start = tuple(start)
        goal = tuple(goal)
        grid = self.env.grid

        current_position = start
        remaining_packages = [tuple(pkg) for pkg in tasks]
        full_robot_path = [current_position]
        pickup_steps = {}
        leg_histories = []

        while len(remaining_packages) > 0:
            best_pkg = None
            best_path = None
            best_hist = None
            min_cost = float("inf")

            for pkg in remaining_packages:
                temp_path, temp_hist = self.find_best_path(current_position, pkg, grid)
                if temp_path[-1] == pkg:
                    cost = self.calculate_cost(temp_path, grid)
                    if cost < min_cost:
                        min_cost = cost
                        best_pkg = pkg
                        best_path = temp_path
                        best_hist = temp_hist

            if best_pkg is None:
                print("Warning: Could not reach remaining packages!")
                break

            full_robot_path.extend(best_path[1:])
            current_position = best_pkg
            remaining_packages.remove(best_pkg)
            pickup_steps[best_pkg] = len(full_robot_path) - 1
            leg_histories.append(best_hist)

            path_to_drop, drop_hist = self.find_best_path(current_position, goal, grid)
            full_robot_path.extend(path_to_drop[1:])
            current_position = path_to_drop[-1]
            leg_histories.append(drop_hist)

        path_to_charge, charge_hist = self.find_best_path(current_position, start, grid)
        full_robot_path.extend(path_to_charge[1:])
        leg_histories.append(charge_hist)

        history = (
            [sum(h[i] for h in leg_histories) for i in range(self.max_iter)]
            if leg_histories
            else [0.0] * self.max_iter
        )
        ev = self.env.evaluate_path(full_robot_path, start, start)
        return {
            "path": full_robot_path,
            "history": history,
            "cost": ev["cost"],
            "length": ev["length"],
            "risk_hits": ev["risk_hits"],
            "valid": ev["valid"],
            "time": time.perf_counter() - t0,
            "pickup_steps": pickup_steps,
        }