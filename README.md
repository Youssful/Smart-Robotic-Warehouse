# Smart Robotic Warehouse

A Python simulation for comparing routing algorithms in warehouse environments. The robot starts at a charging station, collects packages, visits a drop-off zone, and optionally returns to the charging station. Three metaheuristic solvers compete on Easy, Medium, and Hard grids while Matplotlib displays convergence and robot-path animations.

## Features

- Three warehouse maps: Easy, Medium, and Hard
- Obstacles, risk zones, charging station, drop-off zone, and package locations
- Three routing solvers:
  - Ant Colony Optimization (ACO)
  - Genetic Algorithm (GA)
  - Particle Swarm Optimization (PSO)
- Solver comparison with cost, path length, risk hits, validity, and execution time
- Convergence plots
- Step-by-step animated visualization of the best route

## Project Structure

```text
Smart-Robotic-Warehouse/
├── env.py               # Warehouse grids, environment model, and path evaluation
├── main.py              # Runs all solvers and creates plots and animations
├── requirements.txt     # Project dependencies
└── solvers/
    ├── aco_solver.py    # Ant Colony Optimization implementation
    ├── ga_solver.py     # Genetic Algorithm implementation
    └── pso_solver.py    # Particle Swarm Optimization implementation
```

## Requirements

- Python 3.9 or newer
- NumPy
- Matplotlib

## Installation

Clone the repository and install the external dependencies:

```bash
git clone https://github.com/Youssful/Smart-Robotic-Warehouse.git
cd Smart-Robotic-Warehouse
python -m pip install numpy matplotlib
```

## Usage

Run the comparison from the project root:

```bash
python main.py
```

The program:

1. Loads all warehouse maps.
2. Runs ACO, GA, and PSO on each map.
3. Prints a performance table to the terminal.
4. Opens a convergence plot for the map.
5. Animates the route selected by the lowest-cost valid solver.

The selected route is displayed on the grid with these elements:

- **White:** free cell
- **Gray:** shelf or wall
- **Dark red:** risk zone
- **Blue:** charging station and robot path
- **Green:** drop-off zone
- **Gold:** package location

## Algorithm Configuration

Solvers use deterministic default seeds, so repeated runs are reproducible.

| Solver | Default iterations | Main parameters |
|---|---:|---|
| ACO | 100 | 20 ants, `alpha=1.0`, `beta=3.0`, `rho=0.1` |
| GA | 100 | 25 population, 25% mutation, tournament size 3 |
| PSO | 15 | 10 particles per step, 10 internal optimization iterations |

Solver parameters can be changed in `main.py` or directly in the solver constructors.

## Environment and Cost Model

`WarehouseEnv` represents the warehouse as a 2D NumPy grid:

- `0`: free space
- `1`: wall or shelf
- `2`: risk zone

The cost model is:

- Free step: 1
- Risk step: 6
- Invalid, wall, or out-of-bounds step: 1000

A route is considered valid only if it starts at the charging station, ends at the charging station, follows adjacent grid moves, avoids walls and out-of-bounds positions, and reaches all package locations.

## Reproducibility

ACO and GA use Python's `random.Random` seeded by each solver. PSO seeds NumPy's random generator. The default seed is `42`; pass a different seed when constructing a solver to vary the search.
