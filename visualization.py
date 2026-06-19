import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import sys

class Visualizer:
    def __init__(self, env, agents=[], max_timesteps=None):
        self.env = env
        self.agents = agents
        self.max_timesteps = max_timesteps
        
        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(14, 7))
        
        # STRICT Color mapping based on ICAART literature Section 4.1:
        # 0: Navigable (White), 1: Hole/Wall (Black), 2: Pickup (Green), 3: Delivery (Dark Gray)
        cmap = mcolors.ListedColormap(['white', 'black', 'green', 'darkgray'])
        bounds = [-0.5, 0.5, 1.5, 2.5, 3.5]
        norm = mcolors.BoundaryNorm(bounds, cmap.N)
        
        self.im = self.ax.imshow(self.env.grid, cmap=cmap, norm=norm, origin='upper')
        
        self.agent_scatter = self.ax.scatter([], [], c='red', s=40, zorder=5, edgecolors='black')
        
        self.ax.set_xlim(-0.5, self.env.cols - 0.5)
        self.ax.set_ylim(self.env.rows - 0.5, -0.5)
        self.ax.set_xticks(np.arange(-0.5, self.env.cols, 1), minor=True)
        self.ax.set_yticks(np.arange(-0.5, self.env.rows, 1), minor=True)
        self.ax.grid(which="minor", color="black", linestyle='-', linewidth=0.5, alpha=0.3)
        self.ax.tick_params(which="minor", bottom=False, left=False)

        self.paused = False
        self.step_requested = False
        self.fig.canvas.mpl_connect('key_press_event', self._on_key_press)

    def render(self, timestep):
        if not plt.fignum_exists(self.fig.number):
            print("\n[VISUALIZER] Window closed. Terminating.")
            sys.exit()

        if self.agents:
            positions = [(a.location[1], a.location[0]) for a in self.agents]
            self.agent_scatter.set_offsets(positions)
            
        limit_str = f" / {self.max_timesteps}" if self.max_timesteps else ""
        self.ax.set_title(f"Automated Sorting Center | Timestep: {timestep}{limit_str}")
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        
        if self.max_timesteps and timestep >= self.max_timesteps and not self.paused:
            self.paused = True
            print(f"\n[VISUALIZER] Reached maximum timestep limit ({self.max_timesteps}). Auto-pausing.")
        
        if self.paused:
            while self.paused and not self.step_requested:
                if not plt.fignum_exists(self.fig.number): sys.exit()
                plt.pause(0.05)
            self.step_requested = False
        else:
            plt.pause(0.01)

    def _on_key_press(self, event):
        if event.key == ' ': self.paused = not self.paused
        elif event.key == 'right' and self.paused: self.step_requested = True