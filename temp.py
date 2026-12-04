from env import RISK
import numpy as np

RISK = 10
WALL = 1000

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
    tasks = [ (12, 15) ]
    return grid

print(create_easy_map())