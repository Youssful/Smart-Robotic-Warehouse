from matplotlib.animation import FuncAnimation
from matplotlib.colors import BoundaryNorm, ListedColormap
import matplotlib.pyplot as plt
import numpy as np

# -----------------------
# from TXT to list part
# -----------------------
def load_map(file):
    the_map = np.loadtxt(file, dtype=int)
    return the_map

my_map = load_map("map1.txt")
mrows, mcolumns = my_map.shape

drop_from_map = np.where(my_map == 5)
drop_point = (drop_from_map[0][0], drop_from_map[1][0])

charging_from_map = np.where(my_map == -1)
charging_point = (charging_from_map[0][0], charging_from_map[1][0])

packages_from_map = np.where(my_map == 3)
packages_point = list(zip(packages_from_map[0], packages_from_map[1]))

riske_from_map = np.where(my_map == 2)
riske_point = list(zip(riske_from_map[0], riske_from_map[1]))

# --------------
# coding part
# --------------
class PSOSolver:

    def __init__(self,):
        
        pass

    
    def fitness(position, goal, grid, visited):
        r = int(np.round(position[0]))
        c = int(np.round(position[1]))
        if r < 0 or r >= mrows or c < 0 or c >= mcolumns or grid[r, c] == 1:
            return 10000.0
    
        dist = np.sqrt((r - goal[0]) ** 2 + (c - goal[1]) ** 2)
        penalty = 0.0
    
        if grid[r, c] == 2:
            penalty += 3.0
    
        if (r, c) in visited:
            penalty += 6.0
    
        return dist + penalty
    
    def next_step(current_position, goal, grid, visited):
        particles = 15
        dimensions = 2
        w, c1, c2 = 0.5, 1.5, 1.5
    
        positions = np.array(current_position, dtype=float) + np.random.uniform(
            -1.5, 1.5, (particles, dimensions)
        )
        velocities = np.random.uniform(-0.5, 0.5, (particles, dimensions))
        pbest = positions.copy()
        pbest_fitness = np.array(
            [fitness(p, goal, grid, visited) for p in positions]
        )
        gbest = pbest[np.argmin(pbest_fitness)].copy()
    
        for _ in range(20):
            for i in range(particles):
                r1, r2 = np.random.rand(), np.random.rand()
                velocities[i] = (
                    w * velocities[i]
                    + c1 * r1 * (pbest[i] - positions[i])
                    + c2 * r2 * (gbest - positions[i])
                )
                positions[i] += velocities[i]
    
                fit = fitness(positions[i], goal, grid, visited)
                if fit < pbest_fitness[i]:
                    pbest[i] = positions[i].copy()
                    pbest_fitness[i] = fit
    
            gbest = pbest[np.argmin(pbest_fitness)].copy()
    
        r, c = current_position
        neighbors = [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]
        valid_neighbors = [
            (nr, nc)
            for nr, nc in neighbors
            if 0 <= nr < mrows and 0 <= nc < mcolumns and grid[nr, nc] != 1
        ]
        best_neighbor = min(
            valid_neighbors,
            key=lambda n: (n[0] - gbest[0]) ** 2
            + (n[1] - gbest[1]) ** 2
            + (15.0 if n in visited else 0.0),
        )
        return best_neighbor
    
    def find_path(start, goal, grid):
        current = start
        path = [current]
        visited = {current}
    
        for _ in range(150):
            if current == goal:
                break
            step = next_step(current, goal, grid, visited)
            path.append(step)
            visited.add(step)
            current = step
        return path
    
    def calculate_cost(path, grid):
        cost = 0
        for r, c in path[1:]:
            if grid[r, c] == 2:
                cost += 4
            else:
                cost += 1
        return cost
    
    current_position = charging_point
    remaining_packages = packages_point.copy()
    full_robot_path = [current_position]
    pickup_steps = {}
    
    while len(remaining_packages) > 0:
        best_pkg = None
        best_path = None
        min_cost = float("inf")
        for pkg in remaining_packages:
            temp_path = find_path(current_position, pkg, my_map)
            if temp_path[-1] == pkg:
                cost = calculate_cost(temp_path, my_map)
                if cost < min_cost:
                    min_cost = cost
                    best_pkg = pkg
                    best_path = temp_path
        if best_pkg is None:
            print("Warning: Could not reach remaining packages!")
            break
        full_robot_path.extend(best_path[1:])
        current_position = best_pkg
        remaining_packages.remove(best_pkg)
        pickup_steps[best_pkg] = len(full_robot_path) - 1
    
        path_to_drop = find_path(current_position, drop_point, my_map)
        full_robot_path.extend(path_to_drop[1:])
        current_position = drop_point
    
    path_to_charge = find_path(current_position, charging_point, my_map)
    full_robot_path.extend(path_to_charge[1:])
    
    