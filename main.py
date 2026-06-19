import random
import matplotlib.pyplot as plt
from environment import SortationEnvironment
from task_manager import TaskManager
from visualization import Visualizer

def run_phase_1_test():
    print("--- Phase 1: Academic Environment Verification ---")
    print("Settings: 37x77 Grid, 50 Tasks/Timestep")
    
    # CRITICAL ACADEMIC REQUIREMENT: Set global seed exactly once to ensure replicable benchmarks.
    random.seed(42)
    
    # Initialize the strict 37x77 grid from the paper
    env = SortationEnvironment(rows=37, cols=77)
    
    # Initialize Task Manager (5000 tasks, 50 per step)
    task_manager = TaskManager(env, total_tasks=5000, tasks_per_step=50)
    
    # Initialize Visualizer (No agents yet, pausing at timestep 20 to inspect)
    visualizer = Visualizer(env, agents=[], max_timesteps=20)
    
    print("\nStarting Simulation Loop. Verify the grid layout matches Figure 2.")
    for timestep in range(1, 101):
        # Verify tasks are being generated randomly
        task_manager.generate_tasks_for_timestep(timestep)
        
        # Render the empty board
        visualizer.render(timestep)

    print("Phase 1 Run Complete.")
    plt.ioff()
    plt.show()

if __name__ == "__main__":
    run_phase_1_test()