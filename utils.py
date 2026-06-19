import csv
import matplotlib.pyplot as plt
import numpy as np

def generate_route_heatmaps(env, agents, heuristic_name, selected_agent_ids=[6, 16]):
    """
    Generates the 'Overall route' heatmaps as seen in Figure 6 of the ICAART paper.
    Visited cells are yellow, unvisited cells and walls are dark.
    """
    for agent_id in selected_agent_ids:
        agent = next((a for a in agents if a.id == agent_id), None)
        if not agent:
            continue
            
        grid = np.zeros((env.rows, env.cols))
        for r, c in agent.visited_nodes:
            grid[r, c] = 1
            
        plt.figure(figsize=(10, 5))
        plt.imshow(grid, cmap='viridis', interpolation='nearest')
        plt.title(f"Overall route of Agent {agent_id} ({heuristic_name})")
        plt.axis('off')
        
        filename = f"route_agent_{agent_id}_{heuristic_name}.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"    [VISUALIZER] Saved academic heatmap: '{filename}'")

def generate_academic_charts(csv_filename, timeseries_data, total_tasks, task_freq, ts_agents, ts_cap):
    """Generates the 3 exact graphs shown in the ICAART paper with dynamic labels."""
    print("\n[VISUALIZER] Generating academic graphs...")
    
    # 1. Plot Makespan Chart
    data = {}
    x_labels = []
    
    with open(csv_filename, mode="r") as file:
        reader = csv.DictReader(file)
        for row in reader:
            heuristic = row["Heuristic"]
            makespan = float(row["Makespan"])
            label = f"{row['Capacity']}\n{row['Agents']}"
            
            if label not in x_labels:
                x_labels.append(label)
            if heuristic not in data:
                data[heuristic] = []
            data[heuristic].append(makespan)

    plt.figure(figsize=(12, 6))
    # Colors matching the paper exactly
    colors = {"Da2p": "#2ca02c", "Cpd": "#ff7f0e", "Ht2a": "#d62728", "CB": "#1f77b4"}
    
    for h_name, makespans in data.items():
        if makespans:
            plt.plot(x_labels, makespans, marker='o', label=h_name, color=colors.get(h_name, "black"), linewidth=2)

    plt.title("Comparison of the Methods by Makespan", pad=30, fontsize=14)
    plt.xlabel("Capacity / Agents")
    plt.ylabel("Makespan")
    plt.grid(True, linestyle='--', alpha=0.6)
    
    # Adjusted legend to match the paper (horizontal, no title, no frame, placed cleanly above chart)
    plt.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=4, frameon=False, fontsize=10)
    
    plt.tight_layout()
    plt.savefig("academic_1_makespan_chart.png", dpi=300)
    plt.close()

    # 2. Plot Throughput & Capacity Time-Series Charts (Side-by-Side like the paper)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    window = 50 # Rolling average window to smooth the throughput curve like the paper
    for h_name, series in timeseries_data.items():
        if series['throughput']:
            raw_tp = series['throughput']
            smoothed_tp = [sum(raw_tp[max(0, i-window):i+1]) / min(i+1, window) for i in range(len(raw_tp))]
            # Dynamic label matching the paper format but with variable names
            series_label = f"{h_name}_{ts_agents}_sorting_{ts_cap}"
            ax1.plot(smoothed_tp, label=series_label, color=colors.get(h_name, "black"))
            
    # Dynamic title for throughput
    ax1.set_title(f"Throughput at t ({total_tasks} tasks with freq. {task_freq})")
    ax1.set_xlabel("Timestep")
    ax1.set_ylabel("Tasks Completed")
    ax1.legend()
    
    for h_name, series in timeseries_data.items():
        if series['capacity']:
            series_label = f"{h_name}_{ts_agents}_sorting_{ts_cap}"
            ax2.plot(series['capacity'], label=series_label, color=colors.get(h_name, "black"))
            
    # Dynamic title for capacity
    ax2.set_title(f"Average Capacity Usage ({total_tasks} tasks with freq. {task_freq})")
    ax2.set_xlabel("Timestep")
    ax2.set_ylabel("Capacity")
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig("academic_2_timeseries_charts.png", dpi=300)
    plt.close()
    
    print("    [SUCCESS] Graphs saved as 'academic_1_makespan_chart.png' and 'academic_2_timeseries_charts.png'")