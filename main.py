import time
import random
import csv
import matplotlib.pyplot as plt
from environment import SortationEnvironment
from agent import Agent
from task_manager import TaskManager
from router import Router
from visualization import Visualizer

# ==========================================
# CONFIGURATION TOGGLE
# Change to "benchmark" to run the headless data collection
# ==========================================
RUN_MODE = "benchmark" 

def run_visual_mode():
    """Runs the mock board with real-time Matplotlib visualization."""
    print("--- Initializing VISUAL MODE ---")
    
    # CRITICAL ACADEMIC REQUIREMENT: Set global seed exactly once
    random.seed(42)
    
    env = SortationEnvironment(rows=37, cols=77)
    task_manager = TaskManager(env, total_tasks=5000, tasks_per_step=50)
    router = Router(env)
    
    # Instantiate 10 agents with capacity 5, starting in the middle corridor
    agents = [
        Agent(i, (18, 10 + (i * 5)), capacity=5, collision_avoidance=True) 
        for i in range(10)
    ]
    
    visualizer = Visualizer(env, agents=agents, max_timesteps=400)
    
    print("\nStarting Simulation Loop. You should see agents taking tasks and avoiding collisions.")
    for timestep in range(1, 401):
        task_manager.generate_tasks_for_timestep(timestep)
        
        # Test out the Hausdorff distance heuristic visually
        router.assign_tasks_ht2a(agents, task_manager.unassigned_tasks, timestep)
        
        for agent in agents:
            agent.step(router, timestep)
            
        occupied_locations = {}
        for agent in agents:
            if agent.location in occupied_locations:
                print(f"\n💥 FATAL COLLISION DETECTED AT TIMESTEP {timestep} | Loc: {agent.location} 💥")
                visualizer.paused = True 
                break 
            occupied_locations[agent.location] = agent

        visualizer.render(timestep)

    print("Visual Run Complete.")
    visualizer.save_final_routes("phase_2_trajectories.png")
    plt.ioff()
    plt.show()

def run_headless_simulation(env_rows, env_cols, num_agents, agent_cap, total_tasks, heuristic_name, collision_avoidance=True):
    """Runs a fast, headless simulation and extracts metrics precisely as defined in ICAART."""
    # Seed per benchmark run for identical task conditions
    random.seed(42) 
    
    env = SortationEnvironment(rows=env_rows, cols=env_cols)
    task_manager = TaskManager(env, total_tasks=total_tasks, tasks_per_step=50)
    router = Router(env)
    
    agents = [Agent(i, (env.rows // 2, 10 + (i * 2)), capacity=agent_cap, collision_avoidance=collision_avoidance) for i in range(num_agents)]
    
    timestep = 0
    start_time = time.time()
    last_print_time = start_time
    
    while sum(a.tasks_completed for a in agents) < total_tasks:
        timestep += 1
        task_manager.generate_tasks_for_timestep(timestep)
        
        if heuristic_name == "Nearest_Pickup":
            router.assign_tasks_nearest_pickup(agents, task_manager.unassigned_tasks, timestep)
        elif heuristic_name == "Hausdorff_HT2A":
            router.assign_tasks_ht2a(agents, task_manager.unassigned_tasks, timestep)
        elif heuristic_name == "Cost_Based_CB":
            router.assign_tasks_cb(agents, task_manager.unassigned_tasks, timestep)
        elif heuristic_name == "Closeness_Centrality_Cpd":
            router.assign_tasks_cpd(agents, task_manager.unassigned_tasks, timestep)
            
        for agent in agents:
            agent.step(router, timestep)
            
        # Print every 10 timesteps so the user knows the benchmark hasn't frozen!
        if timestep % 10 == 0:
            completed = sum(a.tasks_completed for a in agents)
            curr_time = time.time()
            elapsed = curr_time - last_print_time
            last_print_time = curr_time
            print(f"    ...[T={timestep}] Tasks Completed: {completed}/{total_tasks} | Calc Time (Last 10 steps): {elapsed:.2f}s")

    end_time = time.time()
    
    # 1. Makespan
    makespan = timestep
    
    # 2. Average Path Length
    avg_path_length = sum(a.distance_traveled for a in agents) / num_agents
    
    # 3. Average Space Usage (Ratio of distinct nodes visited to total navigable nodes)
    total_navigable_nodes = sum(1 for r in range(env.rows) for c in range(env.cols) if env.is_navigable(r, c))
    avg_space_usage = sum(len(a.visited_nodes) / total_navigable_nodes for a in agents) / num_agents
    
    return {
        "Makespan": makespan,
        "Avg Path Length": round(avg_path_length, 1),
        "Avg Space Usage": round(avg_space_usage, 2),
        "Compute Time (s)": round(end_time - start_time, 1)
    }

def main():
    if RUN_MODE == "visual":
        run_visual_mode()
    elif RUN_MODE == "benchmark":
        print("============================================================================")
        print(" ICAART 2026 MAPDC FULL BENCHMARKING SUITE")
        print("============================================================================")
        
        # PARAMETERS BASED ON "Opis projektu" & ICAART Paper
        agent_counts = [10, 20, 30]
        capacities = [5, 10, 15, 20, 30]
        
        # SET THIS TO 5000 FOR YOUR FINAL OVERNIGHT RUN (Kept at 500 for testing)
        test_tasks = 500 
        
        heuristics = [
            ("Nearest_Pickup", "D_a2p"),
            ("Closeness_Centrality_Cpd", "C_pd"),
            ("Hausdorff_HT2A", "H_T2A")
        ]
        
        csv_filename = "academic_benchmark_results.csv"
        
        print(f"Generating data for {len(agent_counts) * len(capacities) * len(heuristics)} distinct scenarios.")
        print(f"Results will be written live to '{csv_filename}'.\n")
        
        # Open CSV file to stream results so data isn't lost if you cancel midway
        with open(csv_filename, mode="w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["Agents", "Capacity", "Heuristic", "Tasks", "Makespan", "Avg Path Length", "Avg Space Usage", "Compute Time (s)"])
            
            for num_agents in agent_counts:
                for cap in capacities:
                    print(f"\n--- Running Scenario: {num_agents} Agents | Capacity {cap} ---")
                    
                    for h_func, h_name in heuristics:
                        print(f"  > Evaluating {h_name}...")
                        res = run_headless_simulation(37, 77, num_agents, cap, test_tasks, h_func, True)
                        
                        # Write the row immediately to the file
                        writer.writerow([
                            num_agents, cap, h_name, test_tasks,
                            res["Makespan"], res["Avg Path Length"], 
                            res["Avg Space Usage"], res["Compute Time (s)"]
                        ])
                        
                        print(f"    [Result] Makespan: {res['Makespan']} | Path: {res['Avg Path Length']} | Space: {res['Avg Space Usage']}")
        
        print("\n============================================================================")
        print(f" BENCHMARK COMPLETE! Full data saved to '{csv_filename}'")
        print("============================================================================")
    else:
        print("Invalid RUN_MODE selected.")

if __name__ == "__main__":
    main()