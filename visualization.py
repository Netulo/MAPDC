import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np

class Visualizer:
    def __init__(self, env, agents):
        self.env = env
        self.agents = agents
        
        # Enable interactive mode for real-time updating
        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(12, 6))
        
        # Color mapping based on literature:
        # 0: Navigable (White), 1: Hole (Black), 2: Pickup (Green), 3: Delivery (Dark Gray)
        cmap = mcolors.ListedColormap(['white', 'black', 'green', 'darkgray'])
        bounds = [-0.5, 0.5, 1.5, 2.5, 3.5]
        norm = mcolors.BoundaryNorm(bounds, cmap.N)
        
        self.im = self.ax.imshow(self.env.grid, cmap=cmap, norm=norm, origin='upper')


        
        # Initialize an empty scatter plot for agents
        self.agent_scatter = self.ax.scatter([], [], c='red', s=40, zorder=5, edgecolors='black')
        self.ax.set_title("MAPDC Sortation Simulation")
        
        # Ensure axis lines up with NumPy (x=cols, y=rows)
        self.ax.set_xlim(-0.5, self.env.cols - 0.5)
        self.ax.set_ylim(self.env.rows - 0.5, -0.5)

        # Draw explicit gridlines to match the paper's visual style
        self.ax.set_xticks(np.arange(-0.5, self.env.cols, 1), minor=True)
        self.ax.set_yticks(np.arange(-0.5, self.env.rows, 1), minor=True)
        self.ax.grid(which="minor", color="black", linestyle='-', linewidth=0.5, alpha=0.3)
        self.ax.tick_params(which="minor", bottom=False, left=False)
        
        self.intent_lines = []

    def render(self, timestep):
        """Updates the visual frame for the current timestep, including intent lines."""
        if self.agents:
            # Update agent positions
            positions = [(a.location[1], a.location[0]) for a in self.agents]
            self.agent_scatter.set_offsets(positions)
            
            # Clear old intent lines
            for line in self.intent_lines:
                line.remove()
            self.intent_lines = []
            
            # Draw new intent lines
            for agent in self.agents:
                if agent.waypoints:
                    # Find the current target (same logic as the agent's step method)
                    # We import the Manhattan distance logic temporarily for visual parity
                    target = min(agent.waypoints, key=lambda wp: abs(agent.location[0] - wp[0]) + abs(agent.location[1] - wp[1]))
                    
                    # Draw a line from agent (col, row) to target (col, row)
                    line, = self.ax.plot(
                        [agent.location[1], target[1]], 
                        [agent.location[0], target[0]], 
                        color='blue', linestyle='--', linewidth=2, alpha=0.6, zorder=4
                    )
                    self.intent_lines.append(line)
            
        self.ax.set_title(f"Automated Sorting Center | Timestep: {timestep}")
        
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        
        # SLOW DOWN the animation so you can watch their decision making
        import matplotlib.pyplot as plt
        plt.pause(0.1)