import numpy as np

class SortationEnvironment:
    def __init__(self, rows=37, cols=77):
        self.rows = rows
        self.cols = cols
        
        # Grid Representation:
        # 0 = Navigable Space
        # 1 = Sortation Hole (Obstacle)
        # 2 = Pickup Station
        # 3 = Delivery Point
        self.grid = np.zeros((self.rows, self.cols), dtype=np.int8)
        
        self.pickup_locations = []
        self.delivery_locations = []
        self.holes = []
        
        self._build_layout()

    def _build_layout(self):
        """Constructs the static layout of the sorting center."""
        # Draw perimeter walls (1s = non-navigable)
        self.grid[0, :] = 1
        self.grid[self.rows - 1, :] = 1
        self.grid[:, 0] = 1
        self.grid[:, self.cols - 1] = 1
        
        # 1. Pickup Stations: Spaced out along the top and bottom inner edges
        for c in range(2, self.cols - 2, 4):
            self.grid[1, c] = 2  # Top row pickups
            self.pickup_locations.append((1, c))
            
            self.grid[self.rows - 2, c] = 2  # Bottom row pickups
            self.pickup_locations.append((self.rows - 2, c))

        # 2. Sortation Holes & Delivery Points: Distributed centrally
        # We start at row 4 to leave a navigation corridor, spacing them like a checkerboard
        for r in range(4, self.rows - 4, 3):
            for c in range(4, self.cols - 4, 4):
                self.grid[r, c] = 1  # The hole itself
                self.holes.append((r, c))
                
                # Delivery points are adjacent to the holes
                self.grid[r, c + 1] = 3
                self.delivery_locations.append((r, c + 1))

    def is_navigable(self, r, c):
        """Checks if a cell is within bounds and not a hole."""
        if 0 <= r < self.rows and 0 <= c < self.cols:
            return self.grid[r, c] != 1
        return False