import random
import matplotlib.pyplot as plt
from environment import SortationEnvironment
from task_manager import TaskManager
from visualization import Visualizer
from agent import Agent
from router import Router

def run_phase_2_test():
    print("--- Phase 2: Agent Logic & True MAPF Verification ---")
    print("Settings: 37x77 Grid, 10 Agents (Capacity 5), Nearest Pickup Heuristic")
    
    # CRITICAL ACADEMIC REQUIREMENT: Set global seed exactly once
    random.seed(42)
    
    env = SortationEnvironment(rows=37, cols=77)
    task_manager = TaskManager(env, total_tasks=5000, tasks_per_step=50)
    router = Router(env)
    
    # Instantiate 10 agents with capacity 5, starting in the middle corridor
    # collision_avoidance=True enables the Space-Time A* and Reservation tables
    agents = [
        Agent(i, (18, 10 + (i * 5)), capacity=5, collision_avoidance=True) 
        for i in range(10)
    ]
    
    # We pass the agents to the visualizer now
    visualizer = Visualizer(env, agents=agents, max_timesteps=400)
    
    print("\nStarting Simulation Loop. You should see agents taking tasks and avoiding collisions.")
    for timestep in range(1, 401):
        task_manager.generate_tasks_for_timestep(timestep)
        
        # 1. Baseline Task Assignment (Equation 1 from paper)
        router.assign_tasks_nearest_pickup(agents, task_manager.unassigned_tasks, timestep)
        
        # 2. Agent Execution Step
        for agent in agents:
            agent.step(router, timestep)
            
        # 3. Strict Collision Monitor (Failsafe)
        occupied_locations = {}
        for agent in agents:
            if agent.location in occupied_locations:
                print(f"\n💥 FATAL COLLISION DETECTED AT TIMESTEP {timestep} | Loc: {agent.location} 💥")
                visualizer.paused = True 
                break 
            occupied_locations[agent.location] = agent

        # Render the board
        visualizer.render(timestep)

    print("Phase 2 Run Complete.")
    
    # Export academic path image!
    visualizer.save_final_routes("phase_2_trajectories.png")
    
    plt.ioff()
    plt.show()

if __name__ == "__main__":
    run_phase_2_test()