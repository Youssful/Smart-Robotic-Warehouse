import numpy as np

FREE = 0
WALL = 1
RISK = 2
STEP_COST = 1.0
RISK_STEP_COST = 5.0
WALL_STEP_COST = 1000.0
INVALID_STEP_COST = 1000.0

MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]


class WarehouseEnv:
    def __init__(self, name, grid, charging_station, tasks, dropoff_point):
        self.name = name
        self.grid = np.array(grid, dtype=int)
        self.rows, self.cols = self.grid.shape
        self.charging_station = charging_station
        self.tasks = tasks
        self.dropoff_point = dropoff_point

    def is_valid(self, pos):
        r, c = pos
        return 0 <= r < self.rows and 0 <= c < self.cols and self.grid[r, c] != WALL

    def get_neighbors(self, pos):
        r, c = pos
        neighbors = []
        for dr, dc in MOVES:
            nxt = (r + dr, c + dc)
            if self.is_valid(nxt):
                neighbors.append(nxt)
        return neighbors

    def get_cost(self, pos):
        r, c = pos
        if not (0 <= r < self.rows and 0 <= c < self.cols):
            return WALL_STEP_COST
        cell = self.grid[r, c]
        if cell == WALL:
            return WALL_STEP_COST
        if cell == RISK:
            return STEP_COST + RISK_STEP_COST
        return STEP_COST

    def evaluate_path(self, path, start, goal):
        if not path or len(path) < 1:
            return {
                "cost": INVALID_STEP_COST,
                "length": 0,
                "risk_hits": 0,
                "collisions": 1,
                "valid": False,
            }

        cost = 0.0
        risk_hits = 0
        collisions = 0
        valid = True

        if path[0] != start:
            cost += INVALID_STEP_COST
            collisions += 1
            valid = False
        if path[-1] != goal:
            cost += INVALID_STEP_COST
            collisions += 1
            valid = False

        for i in range(1, len(path)):
            prev_r, prev_c = path[i - 1]
            curr_r, curr_c = path[i]

            if abs(curr_r - prev_r) + abs(curr_c - prev_c) != 1:
                cost += INVALID_STEP_COST
                collisions += 1
                valid = False
                continue

            if not (0 <= curr_r < self.rows and 0 <= curr_c < self.cols):
                cost += WALL_STEP_COST
                collisions += 1
                valid = False
                continue

            cell = self.grid[curr_r, curr_c]
            if cell == WALL:
                cost += WALL_STEP_COST
                collisions += 1
                valid = False
            elif cell == RISK:
                cost += STEP_COST + RISK_STEP_COST
                risk_hits += 1
            else:
                cost += STEP_COST

        return {
            "cost": cost,
            "length": max(0, len(path) - 1),
            "risk_hits": risk_hits,
            "collisions": collisions,
            "valid": valid,
        }


def _place_shelves(grid, shelf_rows, shelf_cols, height=2, width=5):
    for r in shelf_rows:
        for c in shelf_cols:
            grid[r:r + height, c:c + width] = WALL


def create_easy_map():
    """11x13 warehouse: 1-cell aisles (2-cell center aisle), single-cell RISK blockers."""
    grid = np.zeros((12, 14), dtype=int)
    _place_shelves(grid, shelf_rows=[1, 5, 8], shelf_cols=[1, 6, 11], height=2, width=4)

    risk_cells = [
        (10, 6),
        (0, 6), 
        (5, 0), 
        (7, 7)
    ]
    for r, c in risk_cells:
        grid[r, c] = RISK

    charging_station = (11, 0)
    dropoff_point = (0, 0)
    tasks = [(11, 13), (0, 13)]
    return WarehouseEnv("Easy", grid, charging_station, tasks, dropoff_point)


def create_medium_map():
    """17x20 warehouse: 1-cell aisles with 2-cell central cross-aisles, single-cell RISK blockers."""
    grid = np.zeros((17, 20), dtype=int)
    _place_shelves(grid, shelf_rows=[1, 4, 8, 11, 14], shelf_cols=[1, 7, 14], height=2, width=5)

    risk_cells = [
        (16, 6), (0, 6), 
        (8, 0), (8, 19), 
        (10, 9), (3, 16),
        (13, 3),         
        (5, 6), (11, 6), 
    ]
    for r, c in risk_cells:
        grid[r, c] = RISK

    charging_station = (16, 0)
    dropoff_point = (0, 0)
    tasks = [(16, 19), (10, 12), (0, 19)]
    return WarehouseEnv("Medium", grid, charging_station, tasks, dropoff_point)


def create_hard_map():
    """23x26 warehouse: dense 7x4 rack layout, 1-cell aisles & 2-cell main cross, single-cell RISK blockers."""
    grid = np.zeros((23, 26), dtype=int)
    _place_shelves(grid, shelf_rows=[1, 4, 7, 11, 14, 17, 20], shelf_cols=[1, 7, 14, 20], height=2, width=5)

    risk_cells = [
        (22, 6), (22, 19),
        (0, 6), (0, 19),  
        (11, 0), (11, 25),
        (3, 9), (6, 16),  
        (13, 3), (13, 22),
        (16, 9), (19, 16),
        (5, 6), (15, 6),  
        (8, 19), (18, 19),
    ]
    for r, c in risk_cells:
        grid[r, c] = RISK

    charging_station = (22, 0)
    dropoff_point = (0, 0)
    tasks = [(22, 25), (13, 12), (6, 25), (0, 25)]
    return WarehouseEnv("Hard", grid, charging_station, tasks, dropoff_point)


def get_all_maps():
    return [create_easy_map(), create_medium_map(), create_hard_map()]


if __name__ == "__main__":
    for env in get_all_maps():
        print(f"Map: {env.name} | Shape: {env.rows}x{env.cols} | Tasks: {len(env.tasks)}")
        print(f"  Start: {env.charging_station} | Dropoff: {env.dropoff_point}")


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap

    maps = get_all_maps()
    fig, axes = plt.subplots(1, len(maps), figsize=(18, 6))

    cmap = ListedColormap(["white", "gray", "darkred"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)

    for ax, env in zip(axes, maps):
        ax.imshow(env.grid, cmap=cmap, norm=norm)

        ax.set_xticks(np.arange(-0.5, env.cols, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, env.rows, 1), minor=True)
        ax.grid(which="minor", color="lightgray", linewidth=0.5)
        ax.tick_params(which="minor", bottom=False, left=False)

        ax.plot(env.charging_station[1], env.charging_station[0], "bs", markersize=12, alpha=0.6, label="Start")
        ax.plot(env.dropoff_point[1], env.dropoff_point[0], "gs", markersize=12, alpha=0.7, label="Drop-off")

        if env.tasks:
            t_rows, t_cols = zip(*env.tasks)
            ax.plot(t_cols, t_rows, "y*", markersize=12, markeredgecolor="black", label="Tasks")

        ax.set_title(f"{env.name} ({env.rows}x{env.cols})")
        ax.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    plt.show()