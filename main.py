
from env import WarehouseEnv, get_all_maps
from solvers.ga_solver import GaSolver
from solvers.aco_solver import AcoSolver
from matplotlib.animation import FuncAnimation
from matplotlib.colors import BoundaryNorm, ListedColormap
import matplotlib.pyplot as plt
import numpy as np

def main():

    Solvers = [ AcoSolver , GaSolver]
    Grids = get_all_maps()
    for grid in Grids:
        
        print(f"========== {grid.name} Enviroment ==========")

        for solver_temp in Solvers:
            
            solver = solver_temp(grid)
            start = grid.charging_station
            goal = grid.dropoff_point
            tasks = grid.tasks # List of tuples
            Dict = solver.solve(grid)
            path = Dict["path"]
            count = len(path)

            print(count)
            
            



# ---------------------------
# drawing and animation part
# ---------------------------
#fig, ax = plt.subplots(figsize=(9, 7))
#fig.canvas.manager.set_window_title("Robot Map")
#drown_map = np.where((my_map == 1) | (my_map == 2) | (my_map == 5), my_map, 0)
#map_colors = ListedColormap(["white", "gray", "darkred", "green"])
#map_bounds = [-0.5, 0.5, 1.5, 2.5, 5.5]
#map_norm = BoundaryNorm(map_bounds, map_colors.N)
#ax.imshow(drown_map, cmap=map_colors, norm=map_norm)
#
#ax.set_xticks(np.arange(-0.5, mcolumns, 1), minor=True)
#ax.set_yticks(np.arange(-0.5, mrows, 1), minor=True)
#ax.grid(which="minor", color="lightgray", linestyle="-", linewidth=0.5)
#ax.tick_params(which="minor", bottom=False, left=False)
#
#ax.plot(
#    charging_point[1],
#    charging_point[0],
#    marker="s",
#    markersize=26,
#    color="blue",
#    alpha=0.4,
#    linestyle="None",
#    label="Charging Station",
#)
#
#
#(stars_line,) = ax.plot(
#    [],
#    [],
#    marker="*",
#    markersize=16,
#    color="gold",
#    markeredgecolor="black",
#    linestyle="None",
#    label="Packages",
#)
#
#ax.plot([], [], marker="s", markersize=12, color="darkred", linestyle="None", label="Risk Zone")
#ax.plot([], [], marker="s", markersize=12, color="green", linestyle="None", label="Drop-off Zone")
#
#(trail_line,) = ax.plot(
#    [],
#    [],
#    color="blue",
#    linestyle="--",
#    linewidth=2
#    )
#
#(robot_head,) = ax.plot(
#    [],
#    [],
#    marker="o",
#    markersize=11,
#    color="blue",
#    linestyle="None",
#    label="Robot"
#)
#
#ax.legend(
#    loc="upper center",
#    bbox_to_anchor=(0.5, 1.13),
#    ncol=3,
#    frameon=True,
#    fontsize=10,
#)
#def update(frame):
#    tail_length = 6
#    start_idx = max(0, frame - tail_length)
#
#
#    recent_steps = full_robot_path[start_idx : frame + 1]
#    rows, cols = zip(*recent_steps)
#    trail_line.set_data(cols, rows)
#
#
#    curr_r, curr_c = full_robot_path[frame]
#    robot_head.set_data([curr_c], [curr_r])
#
#
#    visible_pkgs = [pkg for pkg, step in pickup_steps.items() if frame < step]
#    if visible_pkgs:
#        p_rows, p_cols = zip(*visible_pkgs)
#        stars_line.set_data(p_cols, p_rows)
#    else:
#        stars_line.set_data([], [])
#
#
#    current_cost = calculate_cost(full_robot_path[: frame + 1], my_map)
#    ax.set_title(
#        f"Smart Warehouse | Cost: {current_cost} Steps | Step: {frame}/{len(full_robot_path)-1}",
#        fontsize=13,
#        fontweight="bold",
#        pad=65,
#    )
#    return trail_line, robot_head, stars_line
#
#ani = FuncAnimation(
#    fig, update, frames=len(full_robot_path), interval=300, repeat=False
#)
#plt.tight_layout()
#plt.show()
#