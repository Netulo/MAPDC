import time
import random
import csv
import multiprocessing
import os

# CRITICAL FOR HEADLESS & MULTIPROCESSING: Force Matplotlib to use a non-GUI backend
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import numpy as np
from concurrent.futures import ProcessPoolExecutor, wait

from environment import SortationEnvironment
from agent import Agent
from task_manager import TaskManager
from router import Router
from visualization import Visualizer
from utils import generate_route_heatmaps, generate_academic_charts

# ==========================================
# GLOBAL SIMULATION CONFIGURATION
# ==========================================
RUN_MODE = "benchmark"  # Options: "visual", "benchmark"
RANDOM_SEED = 42
OUTPUT_DIR = "benchmark_results"  # Folder where all CSVs and Graphs will be saved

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
BENCHMARK_TOTAL_TASKS = 500    # Tip: Set to 5000 for your final overnight run
BENCHMARK_TASK_FREQ = 50
BENCHMARK_AGENT_COUNTS = [10, 20, 30]
BENCHMARK_CAPACITIES = [5, 10, 15, 20, 30]
BENCHMARK_MAX_CORES = None     # Set to an int to limit CPU usage, or None to use all available cores

# --- ACADEMIC GRAPH TRACKING (Matches the paper) ---
TRACK_AGENT_COUNT = 30
TRACK_CAPACITY = 30

def run_visual_mode():
    """Runs the mock board with real-time Matplotlib visualization."""
    matplotlib.use('TkAgg') 
    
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
    
    actual_output_dir = os.path.join(OUTPUT_DIR, f"visual_tasks_{VISUAL_TOTAL_TASKS}_seed_{RANDOM_SEED}")
    os.makedirs(actual_output_dir, exist_ok=True)
    visualizer.save_final_routes(os.path.join(actual_output_dir, "phase_2_trajectories.png"))
    plt.ioff()
    plt.show()

def run_headless_simulation(env_rows, env_cols, num_agents, agent_cap, total_tasks, task_freq, heuristic_name, collision_avoidance=True, save_heatmaps=False, status_dict=None, task_name=None, output_dir="."):
    """Runs a fast, headless simulation and extracts metrics precisely as defined in ICAART."""
    random.seed(RANDOM_SEED) 
    env = SortationEnvironment(rows=env_rows, cols=env_cols)
    task_manager = TaskManager(env, total_tasks=total_tasks, tasks_per_step=task_freq)
    router = Router(env)
    
    agents = [Agent(i, (env.rows // 2, 10 + (i * 2)), capacity=agent_cap, collision_avoidance=collision_avoidance) for i in range(num_agents)]
    
    timestep = 0
    start_time = time.time()
    timeseries = {'throughput': [], 'capacity': []}
    
    # DYNAMIC TIMEOUT: Scale the timeout based on task volume.
    # Prevents "Route Thrashing" from keeping the CPU hostage all night.
    MAX_ALLOWED_TIMESTEPS = total_tasks * 6 
    
    while sum(a.tasks_completed for a in agents) < total_tasks:
        if timestep >= MAX_ALLOWED_TIMESTEPS:
            break
            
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
        
        if save_heatmaps:
            timeseries['throughput'].append(curr_completed - prev_completed)
            timeseries['capacity'].append(sum(a.current_load for a in agents) / num_agents)
            
        # Broadcast live timestep updates to the Dashboard
        if status_dict is not None and task_name is not None and timestep % 50 == 0:
            state = status_dict[task_name]
            state['timestep'] = timestep
            state['progress'] = f"{curr_completed}/{total_tasks}"
            status_dict[task_name] = state

    end_time = time.time()
    
    avg_path_length = sum(a.distance_traveled for a in agents) / num_agents
    total_navigable_nodes = sum(1 for r in range(env.rows) for c in range(env.cols) if env.is_navigable(r, c))
    avg_space_usage = sum(len(a.visited_nodes) / total_navigable_nodes for a in agents) / num_agents
    
    if save_heatmaps:
        generate_route_heatmaps(env, agents, heuristic_name, selected_agent_ids=[6, 16], output_dir=output_dir)
    
    return {
        "Makespan": timestep,
        "Avg Path Length": round(avg_path_length, 1),
        "Avg Space Usage": round(avg_space_usage, 2),
        "Compute Time (s)": round(end_time - start_time, 1),
        "Timeseries": timeseries,
        "Timeout_Hit": (timestep >= MAX_ALLOWED_TIMESTEPS)
    }

def _simulation_worker(params):
    """Isolated worker function for multiprocessing."""
    env_rows, env_cols, num_agents, cap, test_tasks, task_freq, h_func, h_name, ts_agents, ts_cap, status_dict, task_name, output_dir = params
    
    # Broadcast to dashboard that this core has started working
    state = status_dict[task_name]
    state['status'] = 'RUNNING'
    state['start_time'] = time.time()
    status_dict[task_name] = state
    
    save_heatmaps = (num_agents == ts_agents and cap == ts_cap)
    res = run_headless_simulation(env_rows, env_cols, num_agents, cap, test_tasks, task_freq, h_func, True, save_heatmaps, status_dict, task_name, output_dir)
    
    return num_agents, cap, h_name, res, task_name

def main():
    if RUN_MODE == "visual":
        run_visual_mode()
    elif RUN_MODE == "benchmark":
        system_cores = multiprocessing.cpu_count()
        cores = min(system_cores, BENCHMARK_MAX_CORES) if BENCHMARK_MAX_CORES else system_cores
        
        agent_counts = BENCHMARK_AGENT_COUNTS
        capacities = BENCHMARK_CAPACITIES
        test_tasks = BENCHMARK_TOTAL_TASKS 
        task_freq = BENCHMARK_TASK_FREQ
        ts_agents = TRACK_AGENT_COUNT 
        ts_cap = TRACK_CAPACITY    
        
        heuristics = [
            ("Nearest_Pickup", "Da2p"),
            ("Closeness_Centrality_Cpd", "Cpd"),
            ("Hausdorff_HT2A", "Ht2a"),
            ("Cost_Based_CB", "CB")
        ]
        
        # Ensure output directory exists and is unique to the run parameters
        actual_output_dir = os.path.join(OUTPUT_DIR, f"tasks_{test_tasks}_seed_{RANDOM_SEED}")
        os.makedirs(actual_output_dir, exist_ok=True)
        csv_filename = os.path.join(actual_output_dir, "academic_benchmark_results.csv")
        
        paper_timeseries_data = {h_name: {'throughput': [], 'capacity': []} for _, h_name in heuristics}
        
        # Setup Shared Memory for the Live Dashboard
        manager = multiprocessing.Manager()
        status_dict = manager.dict()
        
        tasks = []
        for num_agents in agent_counts:
            for cap in capacities:
                for h_func, h_name in heuristics:
                    task_name = f"{h_name}({num_agents}A/C{cap})"
                    status_dict[task_name] = {
                        'status': 'QUEUED', 
                        'start_time': None, 
                        'timestep': 0, 
                        'progress': f"0/{test_tasks}"
                    }
                    tasks.append((GRID_ROWS, GRID_COLS, num_agents, cap, test_tasks, task_freq, h_func, h_name, ts_agents, ts_cap, status_dict, task_name, actual_output_dir))
        
        # LONG-JOB-FIRST SCHEDULING
        def estimate_complexity(t):
            num_ag = t[2]
            cp = t[3]
            h_name = t[7]
            h_weight = 1000 if h_name == "Da2p" else 0 
            return h_weight + (num_ag * 10) + cp
            
        tasks.sort(key=estimate_complexity, reverse=True)
        
        total_scenarios = len(tasks)
        current_scenario = 0
        completed_history = []
        deadlocked_history = []
        
        overall_start_time = time.time()
        
        with open(csv_filename, mode="w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["Agents", "Capacity", "Heuristic", "Tasks", "Makespan", "Avg Path Length", "Avg Space Usage", "Compute Time (s)"])
            
            with ProcessPoolExecutor(max_workers=cores) as executor:
                # Submit all tasks. Dictionary maps future -> task_name
                futures = {executor.submit(_simulation_worker, task): task[-1] for task in tasks}
                
                # Dynamic Dashboard Loop
                while futures:
                    # Wait up to 1 second for any task to finish. If none do, it just refreshes the UI.
                    done, _ = wait(futures.keys(), timeout=1.0)
                    
                    for future in done:
                        num_agents, cap, h_name, res, task_name = future.result()
                        
                        writer.writerow([
                            num_agents, cap, h_name, test_tasks,
                            res["Makespan"], res["Avg Path Length"], 
                            res["Avg Space Usage"], res["Compute Time (s)"]
                        ])
                        file.flush()
                        
                        if res.get("Timeseries") and (num_agents == ts_agents and cap == ts_cap):
                            paper_timeseries_data[h_name] = res["Timeseries"]
                        
                        # Update Shared Dict
                        state = status_dict[task_name]
                        state['status'] = 'COMPLETED'
                        status_dict[task_name] = state
                        
                        # Route completed vs deadlocked
                        if res.get('Timeout_Hit'):
                            deadlocked_history.append((task_name, res))
                        else:
                            completed_history.append((task_name, res))
                        
                        del futures[future]
                        current_scenario += 1
                        
                    # ==========================================
                    # RENDER INVERTED LIVE DASHBOARD
                    # ==========================================
                    os.system('cls' if os.name == 'nt' else 'clear')
                    
                    # Gather state variables
                    running_count = 0
                    running_lines = []
                    queued_names = []
                    
                    for t_name, info in status_dict.items():
                        if info['status'] == 'RUNNING':
                            running_count += 1
                            elapsed = time.time() - info['start_time']
                            curr_str, tot_str = info['progress'].split('/')
                            curr, tot = int(curr_str), int(tot_str)
                            percent = (curr / tot) * 100 if tot > 0 else 0
                            bar_len = 20
                            filled = int(bar_len * curr // tot) if tot > 0 else 0
                            bar = '█' * filled + '-' * (bar_len - filled)
                            running_lines.append(f"  > {t_name:<18} | {elapsed:>6.1f}s | Timestep: {info['timestep']:<5} | |{bar}| {info['progress']} ({percent:5.1f}%)")
                        elif info['status'] == 'QUEUED':
                            queued_names.append(t_name)
                    
                    print("============================================================================")
                    
                    # 1. DEADLOCKED SCENARIOS (Top Priority Visibility)
                    if deadlocked_history:
                        print(f"[ ⚠️ DEADLOCKED SCENARIOS ] ({len(deadlocked_history)} total)")
                        recent_deadlocks = deadlocked_history[-10:] # Truncate if there are many
                        if len(deadlocked_history) > 10:
                            print(f"  ... and {len(deadlocked_history) - 10} older deadlocks")
                        for r_name, r_res in recent_deadlocks:
                            ms = r_res['Makespan']
                            print(f"  ❌ {r_name:<18} | Aborted after: {r_res['Compute Time (s)']:>6.1f}s | Timeout Steps: {ms}")
                        print() # Blank line for spacing
                    
                    # 2. COMPLETED SCENARIOS
                    print(f"[ ✓ COMPLETED SCENARIOS ] ({len(completed_history)} total)")
                    if completed_history:
                        recent_completed = completed_history[-8:] # Keep the window fitting tightly
                        if len(completed_history) > 8:
                            print(f"  ... and {len(completed_history) - 8} older scenarios")
                        for r_name, r_res in recent_completed:
                            ms = r_res['Makespan']
                            print(f"  ✓ {r_name:<18} | Computed in: {r_res['Compute Time (s)']:>6.1f}s | Makespan: {ms}")
                    else:
                        print("  (None)")
                        
                    # 3. QUEUED SCENARIOS (Middle-Top)
                    print(f"\n[ WAITING IN QUEUE ] ({len(queued_names)} remaining)")
                    if queued_names:
                        display_queued = queued_names[:8]
                        queue_str = ", ".join(display_queued)
                        if len(queued_names) > 8:
                            queue_str += f", ... and {len(queued_names) - 8} more"
                        print("  " + queue_str)
                    else:
                        print("  (Queue Empty)")
                        
                    # 4. RUNNING SCENARIOS (Middle-Bottom)
                    print(f"\n[ RUNNING SCENARIOS ] ({running_count} active)")
                    if running_lines:
                        for line in running_lines:
                            print(line)
                    else:
                        print("  (None)")
                        
                    # 5. OVERALL PROGRESS & DASHBOARD HEADER (Anchored at the bottom)
                    current_elapsed = time.time() - overall_start_time
                    mins, secs = divmod(current_elapsed, 60)
                    overall_percent = (current_scenario / total_scenarios) * 100
                    
                    print("\n============================================================================")
                    print(f" MAPDC BENCHMARK DASHBOARD  |  Using {cores} Cores  |  Target Tasks: {test_tasks}")
                    print(f" Elapsed Time: {int(mins)}m {secs:04.1f}s  |  Overall Progress: {current_scenario}/{total_scenarios} ({overall_percent:.1f}%)")
                    
                    overall_bar_len = 74
                    overall_filled = int(overall_bar_len * current_scenario // total_scenarios)
                    overall_bar = '█' * overall_filled + '-' * (overall_bar_len - overall_filled)
                    print(f" [{overall_bar}]")
                    print("============================================================================")

        overall_end_time = time.time()
        total_seconds = overall_end_time - overall_start_time
        mins, secs = divmod(total_seconds, 60)
        
        print(f"\n BENCHMARK COMPLETE! Full data saved to '{actual_output_dir}' directory.")
        print(f" TOTAL GRAND ELAPSED TIME: {int(mins)} minutes and {secs:.1f} seconds")
        print("============================================================================")
        
        generate_academic_charts(csv_filename, paper_timeseries_data, test_tasks, task_freq, ts_agents, ts_cap, actual_output_dir)
        
    else:
        print("Invalid RUN_MODE selected.")

if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()