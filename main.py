import time
from environment import SortationEnvironment
from agent import Agent
from task_manager import TaskManager
from router import Router
from visualization import Visualizer
import matplotlib.pyplot as plt

# ==========================================
# CONFIGURATION TOGGLE
# Set to "visual" for the UI debugging board
# Set to "benchmark" for fast data collection
# ==========================================
RUN_MODE = "benchmark" 


def run_visual_mode():
    """Runs the smaller mock board with real-time Matplotlib visualization."""
    print("--- Initializing VISUAL MODE ---")
    env = SortationEnvironment(rows=15, cols=25)
    task_manager = TaskManager(env, total_tasks=500, tasks_per_step=5)
    router = Router(env)
    
    # 3 agents with capacity 5
    agents = [Agent(i, (7, 5 + (i * 5)), capacity=5) for i in range(3)]
    visualizer = Visualizer(env, agents)
    
    print("\nStarting Simulation Loop (Close the plot window to exit)...")
    for timestep in range(1, 201):
        task_manager.generate_tasks_for_timestep()
        # Using the advanced heuristic for visual mode
        router.assign_tasks_ht2a(agents, task_manager.unassigned_tasks)
        
        for agent in agents:
            agent.step(router)
            
        visualizer.render(timestep)

    print("Simulation Run Complete.")
    plt.ioff()
    plt.show()


def run_headless_simulation(env_rows, env_cols, num_agents, agent_cap, total_tasks, heuristic_name):
    """Runs a fast, headless simulation and returns performance metrics."""
    env = SortationEnvironment(rows=env_rows, cols=env_cols)
    task_manager = TaskManager(env, total_tasks=total_tasks, tasks_per_step=50)
    router = Router(env)
    
    # Initialize agents centrally
    agents = [Agent(i, (env.rows // 2, 10 + (i * 2)), capacity=agent_cap) for i in range(num_agents)]
    
    timestep = 0
    start_time = time.time()
    print(f"Running {heuristic_name}...")
    
    # Loop until ALL tasks are physically delivered
    while sum(a.tasks_completed for a in agents) < total_tasks:
        timestep += 1
        task_manager.generate_tasks_for_timestep()
        
        if heuristic_name == "Nearest_Pickup":
            router.assign_tasks_nearest_pickup(agents, task_manager.unassigned_tasks)
        elif heuristic_name == "Hausdorff_HT2A":
            router.assign_tasks_ht2a(agents, task_manager.unassigned_tasks)
        # elif heuristic_name == "Cost_Based_CB":
        #     router.assign_tasks_cb(agents, task_manager.unassigned_tasks)
        elif heuristic_name == "Closeness_Centrality_Cpd":
            router.assign_tasks_cpd(agents, task_manager.unassigned_tasks)
            
        for agent in agents:
            agent.step(router)
            
        if timestep % 500 == 0:
            completed = sum(a.tasks_completed for a in agents)
            print(f"  [Timestep {timestep}] Tasks Completed: {completed}/{total_tasks}")

    end_time = time.time()
    
    # Compile Metrics
    makespan = timestep
    total_distance = sum(a.distance_traveled for a in agents)
    throughput = total_tasks / makespan
    compute_time = end_time - start_time
    
    return {
        "Makespan": makespan,
        "Total Distance": total_distance,
        "Throughput": round(throughput, 2),
        "Compute Time (s)": round(compute_time, 2)
    }


def main():
    if RUN_MODE == "visual":
        run_visual_mode()
    elif RUN_MODE == "benchmark":
        print("--- MAPDC Benchmarking Suite ---")
        print("Settings: 37x77 Grid, 30 Agents, Capacity 30, 5000 Tasks\n")
        
        stats_baseline = run_headless_simulation(37, 77, 30, 30, 5000, "Nearest_Pickup")
        stats_ht2a = run_headless_simulation(37, 77, 30, 30, 5000, "Hausdorff_HT2A")
        stats_cb = run_headless_simulation(37, 77, 30, 30, 5000, "Cost_Based_CB")
        stats_cpd = run_headless_simulation(37, 77, 30, 30, 5000, "Closeness_Centrality_Cpd")
        
        print("\n" + "="*83)
        print("FINAL PERFORMANCE REPORT")
        print("="*83)
        print(f"{'Metric':<18} | {'Nearest Pickup':<14} | {'H_T2A':<12} | {'Cost-Based (CB)':<15} | {'C_pd':<12}")
        print("-" * 83)
        for key in stats_baseline.keys():
            print(f"{key:<18} | {stats_baseline[key]:<14} | {stats_ht2a[key]:<12} | {stats_cb[key]:<15} | {stats_cpd[key]:<12}")
        print("="*83)
    else:
        print("Invalid RUN_MODE selected.")

if __name__ == "__main__":
    main()