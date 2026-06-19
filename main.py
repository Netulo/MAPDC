import time
import random
import csv
import matplotlib.pyplot as plt
import numpy as np
from environment import SortationEnvironment
from agent import Agent
from task_manager import TaskManager
from router import Router
from visualization import Visualizer
from utils import generate_route_heatmaps, generate_academic_charts

# ==========================================
# GLOBAL SIMULATION CONFIGURATION
# Easily manage experiment parameters from this dashboard
# ==========================================
RUN_MODE = "benchmark"  # Options: "visual", "benchmark"
RANDOM_SEED = 42

# --- Environment Settings ---
GRID_ROWS = 37
GRID_COLS = 77

# --- VISUAL MODE SETTINGS ---
VISUAL_TOTAL_TASKS = 5000
VISUAL_TASK_FREQ = 50
VISUAL_NUM_AGENTS = 10
VISUAL_AGENT_CAPACITY = 5
VISUAL_MAX_TIMESTEPS = 400

# --- BENCHMARK MODE SETTINGS ---
BENCHMARK_TOTAL_TASKS = 5000    # Tip: Set to 5000 for your final overnight run
BENCHMARK_TASK_FREQ = 50
BENCHMARK_AGENT_COUNTS = [10, 20, 30]
BENCHMARK_CAPACITIES = [5, 10, 15, 20, 30]

# --- ACADEMIC GRAPH TRACKING (Matches the paper) ---
TRACK_AGENT_COUNT = 30
TRACK_CAPACITY = 30

def run_visual_mode():
    """Runs the mock board with real-time Matplotlib visualization."""
    print("--- Initializing VISUAL MODE ---")
    random.seed(RANDOM_SEED)
    env = SortationEnvironment(rows=GRID_ROWS, cols=GRID_COLS)
    task_manager = TaskManager(env, total_tasks=VISUAL_TOTAL_TASKS, tasks_per_step=VISUAL_TASK_FREQ)
    router = Router(env)
    
    agents = [
        Agent(i, (GRID_ROWS // 2, 10 + (i * 5)), capacity=VISUAL_AGENT_CAPACITY, collision_avoidance=True) 
        for i in range(VISUAL_NUM_AGENTS)
    ]
    visualizer = Visualizer(env, agents=agents, max_timesteps=VISUAL_MAX_TIMESTEPS)
    
    print("\nStarting Simulation Loop. You should see agents taking tasks and avoiding collisions.")
    for timestep in range(1, VISUAL_MAX_TIMESTEPS + 1):
        task_manager.generate_tasks_for_timestep(timestep)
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

def run_headless_simulation(env_rows, env_cols, num_agents, agent_cap, total_tasks, task_freq, heuristic_name, collision_avoidance=True, save_heatmaps=False):
    """Runs a fast, headless simulation and extracts metrics precisely as defined in ICAART."""
    random.seed(RANDOM_SEED) 
    env = SortationEnvironment(rows=env_rows, cols=env_cols)
    task_manager = TaskManager(env, total_tasks=total_tasks, tasks_per_step=task_freq)
    router = Router(env)
    
    agents = [Agent(i, (env.rows // 2, 10 + (i * 2)), capacity=agent_cap, collision_avoidance=collision_avoidance) for i in range(num_agents)]
    
    timestep = 0
    start_time = time.time()
    last_print_time = start_time
    
    timeseries = {'throughput': [], 'capacity': []}
    
    while sum(a.tasks_completed for a in agents) < total_tasks:
        timestep += 1
        
        prev_completed = sum(a.tasks_completed for a in agents)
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
            
        curr_completed = sum(a.tasks_completed for a in agents)
        
        # Track Time-Series Data only when save_heatmaps flag is True
        if save_heatmaps:
            timeseries['throughput'].append(curr_completed - prev_completed)
            timeseries['capacity'].append(sum(a.current_load for a in agents) / num_agents)
            
        # PROGRESS TRACKER WITH SCENARIO CONTEXT (Single line updating)
        if timestep % 10 == 0:
            curr_time = time.time()
            elapsed = curr_time - last_print_time
            last_print_time = curr_time
            percent = (curr_completed / total_tasks) * 100
            print(f"\r    [{heuristic_name[:12]:<12} | {num_agents:2d} Ag | Cap {agent_cap:2d}] [T={timestep:<5}] Tasks Completed: {curr_completed}/{total_tasks} ({percent:.1f}%) | Calc Time (10 steps): {elapsed:.2f}s", end="", flush=True)

    end_time = time.time()
    print()  # Add a newline so the final results don't overwrite the progress line
    
    avg_path_length = sum(a.distance_traveled for a in agents) / num_agents
    total_navigable_nodes = sum(1 for r in range(env.rows) for c in range(env.cols) if env.is_navigable(r, c))
    avg_space_usage = sum(len(a.visited_nodes) / total_navigable_nodes for a in agents) / num_agents
    
    if save_heatmaps:
        generate_route_heatmaps(env, agents, heuristic_name, selected_agent_ids=[6, 16])
    
    return {
        "Makespan": timestep,
        "Avg Path Length": round(avg_path_length, 1),
        "Avg Space Usage": round(avg_space_usage, 2),
        "Compute Time (s)": round(end_time - start_time, 1),
        "Timeseries": timeseries
    }

def main():
    if RUN_MODE == "visual":
        run_visual_mode()
    elif RUN_MODE == "benchmark":
        print("============================================================================")
        print(" ICAART 2026 MAPDC FULL BENCHMARKING SUITE")
        print("============================================================================")
        
        agent_counts = BENCHMARK_AGENT_COUNTS
        capacities = BENCHMARK_CAPACITIES
        
        # DYNAMIC EXPERIMENT VARIABLES
        test_tasks = BENCHMARK_TOTAL_TASKS 
        task_freq = BENCHMARK_TASK_FREQ
        ts_agents = TRACK_AGENT_COUNT # The agent count used for the timeseries & heatmaps
        ts_cap = TRACK_CAPACITY    # The capacity used for the timeseries & heatmaps
        
        heuristics = [
            ("Nearest_Pickup", "Da2p"),
            ("Closeness_Centrality_Cpd", "Cpd"),
            ("Hausdorff_HT2A", "Ht2a"),
            ("Cost_Based_CB", "CB")
        ]
        
        csv_filename = "academic_benchmark_results.csv"
        
        paper_timeseries_data = {h_name: {'throughput': [], 'capacity': []} for _, h_name in heuristics}
        
        total_scenarios = len(agent_counts) * len(capacities) * len(heuristics)
        current_scenario = 0
        
        print(f"Generating data for {total_scenarios} distinct scenarios.")
        print(f"Results will be written live to '{csv_filename}'.\n")
        
        overall_start_time = time.time()
        
        with open(csv_filename, mode="w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["Agents", "Capacity", "Heuristic", "Tasks", "Makespan", "Avg Path Length", "Avg Space Usage", "Compute Time (s)"])
            
            for num_agents in agent_counts:
                for cap in capacities:
                    print(f"\n--- Running Scenario Group: {num_agents} Agents | Capacity {cap} ---")
                    
                    for h_func, h_name in heuristics:
                        
                        # Calculate and print Overall Progress Bar
                        overall_percent = (current_scenario / total_scenarios) * 100
                        bar_len = 40
                        filled = int(bar_len * current_scenario // total_scenarios)
                        bar = '█' * filled + '-' * (bar_len - filled)
                        print(f"\n[OVERALL PROGRESS: |{bar}| {current_scenario}/{total_scenarios} Scenarios ({overall_percent:.1f}%)]")
                        
                        print(f"  > Evaluating {h_name}...")
                        
                        save_heatmaps = (num_agents == ts_agents and cap == ts_cap)
                        res = run_headless_simulation(GRID_ROWS, GRID_COLS, num_agents, cap, test_tasks, task_freq, h_func, True, save_heatmaps)
                        
                        if save_heatmaps:
                            paper_timeseries_data[h_name] = res["Timeseries"]
                        
                        writer.writerow([
                            num_agents, cap, h_name, test_tasks,
                            res["Makespan"], res["Avg Path Length"], 
                            res["Avg Space Usage"], res["Compute Time (s)"]
                        ])
                        
                        print(f"    [Result] Makespan: {res['Makespan']} | Path: {res['Avg Path Length']} | Space: {res['Avg Space Usage']}")
                        current_scenario += 1
                        
        # Final 100% Bar
        bar = '█' * 40
        print(f"\n[OVERALL PROGRESS: |{bar}| {total_scenarios}/{total_scenarios} Scenarios (100.0%)]")
        
        overall_end_time = time.time()
        total_seconds = overall_end_time - overall_start_time
        mins, secs = divmod(total_seconds, 60)
        
        print("\n============================================================================")
        print(f" BENCHMARK COMPLETE! Full data saved to '{csv_filename}'")
        print(f" TOTAL GRAND ELAPSED TIME: {int(mins)} minutes and {secs:.1f} seconds")
        print("============================================================================")
        
        # Generate the final academic charts with dynamic data!
        generate_academic_charts(csv_filename, paper_timeseries_data, test_tasks, task_freq, ts_agents, ts_cap)
        
    else:
        print("Invalid RUN_MODE selected.")

if __name__ == "__main__":
    main()