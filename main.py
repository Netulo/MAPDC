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
RUN_MODE = "visual" 
DYNAMIC_ARRIVAL = True


def run_visual_mode():
    """Runs the smaller mock board with real-time Matplotlib visualization."""
    print("--- Initializing VISUAL MODE ---")
    env = SortationEnvironment(rows=15, cols=25)
    
    # FIX: Hardcode 500 tasks and 5 per step for the mini-board, while passing the toggle
    task_manager = TaskManager(env, total_tasks=500, tasks_per_step=5, dynamic_arrival=DYNAMIC_ARRIVAL)
    router = Router(env)
    
    # 3 agents with capacity 5
    agents = [Agent(i, (7, 5 + (i * 5)), capacity=5, collision_avoidance=True) for i in range(3)]
    visualizer = Visualizer(env, agents)
    
    print("\nStarting Simulation Loop (Close the plot window to exit)...")
    for timestep in range(1, 201):
        # 1. Generate tasks (now aware of time)
        task_manager.generate_tasks_for_timestep(timestep)
        
        # Using the advanced heuristic for visual mode
        router.assign_tasks_ht2a(agents, task_manager.unassigned_tasks)
        
        for agent in agents:
            agent.step(router, timestep)
            
        # CRASH DETECTOR & FORENSIC DUMP
        occupied_locations = {}
        for agent in agents:
            if agent.location in occupied_locations:
                agent1 = occupied_locations[agent.location]
                agent2 = agent
                
                print("\n" + "!"*55)
                print(f"💥 FATAL COLLISION DETECTED AT TIMESTEP {timestep} 💥")
                print(f"Location: {agent.location}")
                print("!"*55)
                
                # Dump Agent States
                for a in [agent1, agent2]:
                    print(f"\n--- AGENT {a.id} STATE ---")
                    print(f"Current Load: {a.current_load} / {a.capacity}")
                    print(f"Waypoints Remaining: {len(a.waypoints)}")
                    print(f"Target: {a.waypoints[0] if a.waypoints else 'Idle'}")
                    print(f"Planned Path (Next 5 steps): {a.planned_path[:5]}")
                
                # Dump the Master Reservation Table for this specific tile
                print("\n--- MASTER RESERVATION TABLE FOR THIS TILE ---")
                for t in range(timestep - 2, timestep + 8):
                    owner = router.reservations.get((agent.location, t), "EMPTY")
                    marker = " <--- WE ARE HERE" if t == timestep else ""
                    print(f"Timestep {t}: {owner}{marker}")
                
                print("\n" + "="*55)
                print("Simulation frozen. Check the terminal data above.")
                print("="*55)
                
                # Auto-trigger the pause feature we built earlier
                visualizer.paused = True 
                break # Stop checking further collisions to preserve the logs
                
            occupied_locations[agent.location] = agent

        visualizer.render(timestep)

    print("Simulation Run Complete.")
    import matplotlib.pyplot as plt
    plt.ioff()
    plt.show()


def run_headless_simulation(env_rows, env_cols, num_agents, agent_cap, total_tasks, heuristic_name, collision_avoidance=False):
    """Runs a fast, headless simulation and returns performance metrics."""
    env = SortationEnvironment(rows=env_rows, cols=env_cols)
    task_manager = TaskManager(env, total_tasks=total_tasks, tasks_per_step=50, dynamic_arrival=DYNAMIC_ARRIVAL)
    router = Router(env)
    
    # Initialize agents centrally
    agents = [Agent(i, (env.rows // 2, 10 + (i * 2)), capacity=agent_cap, collision_avoidance=collision_avoidance) for i in range(num_agents)]
    
    timestep = 0
    start_time = time.time()
    print(f"Running {heuristic_name}...")
    
    # Loop until ALL tasks are physically delivered
    while sum(a.tasks_completed for a in agents) < total_tasks:
        timestep += 1
        # 1. Generate tasks (now aware of time)
        task_manager.generate_tasks_for_timestep(timestep)
        
        if heuristic_name == "Nearest_Pickup":
            router.assign_tasks_nearest_pickup(agents, task_manager.unassigned_tasks)
        elif heuristic_name == "Hausdorff_HT2A":
            router.assign_tasks_ht2a(agents, task_manager.unassigned_tasks)
        # elif heuristic_name == "Cost_Based_CB":
        #     router.assign_tasks_cb(agents, task_manager.unassigned_tasks)
        elif heuristic_name == "Closeness_Centrality_Cpd":
            router.assign_tasks_cpd(agents, task_manager.unassigned_tasks)
            
        for agent in agents:
            agent.step(router, timestep)
            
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
        
        print("--- Running Ghost Protocol (collision_avoidance=False) ---")
        stats_np_ghost = run_headless_simulation(37, 77, 30, 30, 5000, "Nearest_Pickup", collision_avoidance=False)
        stats_ht2a_ghost = run_headless_simulation(37, 77, 30, 30, 5000, "Hausdorff_HT2A", collision_avoidance=False)
        stats_cpd_ghost = run_headless_simulation(37, 77, 30, 30, 5000, "Closeness_Centrality_Cpd", collision_avoidance=False)
        
        print("\n--- Running True MAPF (collision_avoidance=True) ---")
        stats_np_mapf = run_headless_simulation(37, 77, 30, 30, 5000, "Nearest_Pickup", collision_avoidance=True)
        stats_ht2a_mapf = run_headless_simulation(37, 77, 30, 30, 5000, "Hausdorff_HT2A", collision_avoidance=True)
        stats_cpd_mapf = run_headless_simulation(37, 77, 30, 30, 5000, "Closeness_Centrality_Cpd", collision_avoidance=True)
        
        print("\n" + "="*109)
        print("FINAL PERFORMANCE REPORT")
        print("="*109)
        print(f"{'Metric':<18} | {'NP (Ghost)':<12} | {'H_T2A (Ghost)':<13} | {'C_pd (Ghost)':<12} | {'NP (MAPF)':<12} | {'H_T2A (MAPF)':<12} | {'C_pd (MAPF)':<12}")
        print("-" * 109)
        for key in stats_np_ghost.keys():
            print(f"{key:<18} | {stats_np_ghost[key]:<12} | {stats_ht2a_ghost[key]:<13} | {stats_cpd_ghost[key]:<12} | {stats_np_mapf[key]:<12} | {stats_ht2a_mapf[key]:<12} | {stats_cpd_mapf[key]:<12}")
        print("="*109)
    else:
        print("Invalid RUN_MODE selected.")

if __name__ == "__main__":
    main()