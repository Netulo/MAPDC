import numpy as np

class SortationEnvironment:
    def __init__(self, rows=37, cols=77):
        self.rows = rows
        self.cols = cols
        
        # 0 = Navigable Space (White)
        # 1 = Wall / Sortation Hole (Black)
        # 2 = Pickup Station (Green)
        # 3 = Delivery Point (Dark Gray)
        self.grid = np.zeros((self.rows, self.cols), dtype=np.int8)
        
        self.pickup_locations = []
        self.delivery_locations = []
        self.holes = []
        
        self._build_layout()

    def _build_layout(self):
        self.grid[0, :] = 1
        self.grid[self.rows - 1, :] = 1
        self.grid[:, 0] = 1
        self.grid[:, self.cols - 1] = 1
        
        for c in range(2, self.cols - 2, 4):
            self.grid[1, c] = 2  
            self.pickup_locations.append((1, c))
            
            self.grid[self.rows - 2, c] = 2  
            self.pickup_locations.append((self.rows - 2, c))


        for r in range(4, self.rows - 3, 4):
            for c in range(4, self.cols - 4, 4):
                self.grid[r, c] = 1 
                self.holes.append((r, c))
                
                self.grid[r, c + 1] = 3
                self.delivery_locations.append((r, c + 1))

    def is_navigable(self, r, c):
        if 0 <= r < self.rows and 0 <= c < self.cols:
            return self.grid[r, c] != 1
        return False