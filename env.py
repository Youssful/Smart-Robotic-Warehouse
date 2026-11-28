import numpy as np

FREE = 0
WALL = 1
RISK = 2
STEP_COST = 1.0
RISK_STEP_COST = 10.0
WALL_STEP_COST = 1000.0
INVALID_STEP_COST = 1000.0

MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]


class WarehouseEnv:
    def __init__(self, name, grid, charging_station, tasks):
        self.name = name
        self.grid = np.array(grid, dtype=int)
        self.rows, self.cols = self.grid.shape
        self.charging_station = charging_station
        self.tasks = tasks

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

    def get_mission_legs(self):
        legs = []
        current = self.charging_station
        for task in self.tasks:
            pickup = task["pickup"]
            dropoff = task["dropoff"]
            legs.append((current, pickup))
            legs.append((pickup, dropoff))
            current = dropoff
        legs.append((current, self.charging_station))
        return legs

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


def _place_shelves(grid, shelf_rows, shelf_cols, height=2, width=6):
    for r in shelf_rows:
        for c in shelf_cols:
            grid[r:r + height, c:c + width] = WALL


def create_easy_map():
    grid = np.zeros((14, 18), dtype=int)
    _place_shelves(grid, shelf_rows=[3, 8], shelf_cols=[2, 10], height=2, width=6)

    risk_cells = [(6, 5), (6, 12), (4, 8), (11, 9)]
    for r, c in risk_cells:
        grid[r, c] = RISK

    charging_station = (12, 1)
    tasks = [
        {"pickup": (12, 15), "dropoff": (2, 12)},
    ]
    return WarehouseEnv("Easy", grid, charging_station, tasks)


def create_medium_map():
    grid = np.zeros((20, 24), dtype=int)
    _place_shelves(grid, shelf_rows=[3, 9, 15], shelf_cols=[2, 9, 16], height=2, width=6)

    risk_cells = [
        (6, 5), (6, 12), (6, 19),
        (12, 4), (12, 11), (12, 18),
        (4, 8), (10, 15), (16, 8),
        (7, 8), (13, 15),
    ]
    for r, c in risk_cells:
        grid[r, c] = RISK

    charging_station = (18, 1)
    tasks = [
        {"pickup": (1, 12), "dropoff": (8, 18)},
        {"pickup": (18, 22), "dropoff": (2, 4)},
    ]
    return WarehouseEnv("Medium", grid, charging_station, tasks)


def create_hard_map():
    grid = np.zeros((26, 30), dtype=int)
    _place_shelves(grid, shelf_rows=[2, 6, 10, 14, 18, 22], shelf_cols=[2, 9, 16, 23], height=2, width=5)

    risk_cells = [
        (4, 4), (4, 11), (4, 18), (4, 25),
        (8, 7), (8, 14), (8, 21),
        (12, 5), (12, 12), (12, 19), (12, 26),
        (16, 8), (16, 15), (16, 22),
        (20, 3), (20, 10), (20, 17), (20, 24),
        (3, 7), (7, 14), (11, 21), (15, 7), (19, 14), (23, 21),
        (5, 14), (9, 21), (13, 8), (17, 15), (21, 22),
    ]
    for r, c in risk_cells:
        grid[r, c] = RISK

    charging_station = (24, 1)
    tasks = [
        {"pickup": (1, 14), "dropoff": (5, 25)},
        {"pickup": (12, 28), "dropoff": (9, 4)},
        {"pickup": (24, 28), "dropoff": (16, 18)},
    ]
    return WarehouseEnv("Hard", grid, charging_station, tasks)


def get_all_maps():
    return [create_easy_map(), create_medium_map(), create_hard_map()]


if __name__ == "__main__":
    for env in get_all_maps():
        print(f"Map: {env.name} | Shape: {env.rows}x{env.cols} | Tasks: {len(env.tasks)}")
        print(f"  Charging Station: {env.charging_station}")
        print(f"  Mission Legs: {env.get_mission_legs()}")