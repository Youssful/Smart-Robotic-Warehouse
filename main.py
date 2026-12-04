from env import get_all_maps
from solvers.aco_solver import ACOSolver
from solvers.ga_solver import GASolver
from solvers.pso_solver import PSOSolver
from matplotlib.animation import FuncAnimation
from matplotlib.colors import BoundaryNorm, ListedColormap
import matplotlib.pyplot as plt
import numpy as np

def first_best_iter(res):
    history = res.get("history", [])
    best_cost = res["cost"]
    for i, val in enumerate(history):
        if abs(val - best_cost) <= 1e-6:
            return i
    return len(history)
    
def plot_convergence(map_name, results):
    plt.figure(figsize=(8, 4))
    for solver_name, res in results.items():
        history = res.get("history", [])
        if history:
            clean_hist = [val if val != float("inf") else np.nan for val in history]
            plt.plot(clean_hist, label=solver_name)
    plt.title(f"Convergence Curve - {map_name} Map")
    plt.xlabel("Iteration")
    plt.ylabel("Best Cost")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def animate_path(env, path, solver_name, pickup_steps=None):
    if not path:
        print(f"Skipping animation for {solver_name} on {env.name}: no valid path found.")
        return

    if pickup_steps is None:
        pickup_steps = {pkg: path.index(pkg) for pkg in env.tasks if pkg in path}

    cum_costs = [0.0]
    for pos in path[1:]:
        cum_costs.append(cum_costs[-1] + env.get_cost(pos))

    fig, ax = plt.subplots(figsize=(9, 7))
    fig.canvas.manager.set_window_title(f"{env.name} Map - {solver_name}")

    map_colors = ListedColormap(["white", "gray", "darkred"])
    map_bounds = [-0.5, 0.5, 1.5, 2.5]
    map_norm = BoundaryNorm(map_bounds, map_colors.N)
    ax.imshow(env.grid, cmap=map_colors, norm=map_norm)

    ax.set_xticks(np.arange(-0.5, env.cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, env.rows, 1), minor=True)
    ax.grid(which="minor", color="lightgray", linestyle="-", linewidth=0.5)
    ax.tick_params(which="minor", bottom=False, left=False)

    ax.plot(
        env.charging_station[1],
        env.charging_station[0],
        marker="s",
        markersize=22,
        color="blue",
        alpha=0.4,
        linestyle="None",
        label="Charging Station",
    )
    ax.plot(
        env.dropoff_point[1],
        env.dropoff_point[0],
        marker="s",
        markersize=22,
        color="green",
        alpha=0.6,
        linestyle="None",
        label="Drop-off Zone",
    )
    ax.plot([], [], marker="s", markersize=12, color="darkred", linestyle="None", label="Risk Zone")

    (stars_line,) = ax.plot(
        [],
        [],
        marker="*",
        markersize=16,
        color="gold",
        markeredgecolor="black",
        linestyle="None",
        label="Packages",
    )
    (trail_line,) = ax.plot([], [], color="blue", linestyle="--", linewidth=2)
    (robot_head,) = ax.plot(
        [],
        [],
        marker="o",
        markersize=11,
        color="blue",
        linestyle="None",
        label="Robot",
    )

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.13),
        ncol=3,
        frameon=True,
        fontsize=10,
    )

    def update(frame):
        tail_length = 6
        start_idx = max(0, frame - tail_length)

        recent_steps = path[start_idx : frame + 1]
        rows, cols = zip(*recent_steps)
        trail_line.set_data(cols, rows)

        curr_r, curr_c = path[frame]
        robot_head.set_data([curr_c], [curr_r])

        visible_pkgs = [
            pkg for pkg in env.tasks if frame < pickup_steps.get(pkg, len(path))
        ]
        if visible_pkgs:
            p_rows, p_cols = zip(*visible_pkgs)
            stars_line.set_data(p_cols, p_rows)
        else:
            stars_line.set_data([], [])

        ax.set_title(
            f"{env.name} ({solver_name}) | Cost: {cum_costs[frame]:.1f} | Step: {frame}/{len(path) - 1}",
            fontsize=13,
            fontweight="bold",
            pad=55,
        )
        return trail_line, robot_head, stars_line

    ani = FuncAnimation(fig, update, frames=len(path), interval=120, repeat=False)
    plt.tight_layout()
    plt.show()


def main():
    solvers = [ACOSolver, GASolver, PSOSolver]
    grids = get_all_maps()

    for grid in grids:
        print(f"\n========== {grid.name} Environment ==========")
        print(f"{'Solver':<12} | {'Cost':<8} | {'Length':<8} | {'Risks':<6} | {'Valid':<6} | {'Time (s)':<8}")
        print("-" * 65)

        start = grid.charging_station
        goal = grid.dropoff_point
        tasks = grid.tasks
        map_results = {}

        for solver_cls in solvers:
            solver = solver_cls(grid)
            res = solver.solve(start, goal, tasks)
            map_results[solver_cls.__name__] = res

            print(
                f"{solver_cls.__name__:<12} | "
                f"{res['cost']:<8.1f} | "
                f"{res['length']:<8} | "
                f"{res['risk_hits']:<6} | "
                f"{str(res['valid']):<6} | "
                f"{res['time']:<8.4f}"
            )

        plot_convergence(grid.name, map_results)

        best_name = min(
            map_results,
            key=lambda k: (
                map_results[k]["cost"],
                first_best_iter(map_results[k]),
                map_results[k]["time"],
            ),
        )
        best_res = map_results[best_name]
        animate_path(grid, best_res["path"], best_name, best_res.get("pickup_steps"))

def first_best_iter(res):
    history = res.get("history", [])
    best_cost = res["cost"]
    for i, val in enumerate(history):
        if abs(val - best_cost) <= 1e-6:
            return i
    return len(history)
if __name__ == "__main__":
    main()  