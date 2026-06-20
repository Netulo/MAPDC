import csv
import matplotlib.pyplot as plt
import numpy as np
import os
import argparse

def generate_route_heatmaps(env, agents, heuristic_name, selected_agent_ids=[6, 16], output_dir="."):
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
        
        filename = os.path.join(output_dir, f"route_agent_{agent_id}_{heuristic_name}.png")
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()

def generate_academic_charts(csv_filename, timeseries_data=None, total_tasks=500, task_freq=50, ts_agents=30, ts_cap=30, output_dir="."):
    print("\n[VISUALIZER] Generating academic graphs...")
    
    raw_data = []
    inferred_total_tasks = total_tasks
    
    with open(csv_filename, mode="r") as file:
        reader = csv.DictReader(file)
        for row in reader:
            raw_data.append({
                "Agents": int(row["Agents"]),
                "Capacity": int(row["Capacity"]),
                "Heuristic": row["Heuristic"],
                "Makespan": float(row["Makespan"])
            })
            if "Tasks" in row:
                inferred_total_tasks = int(row["Tasks"])
            
    raw_data.sort(key=lambda x: (x["Agents"], x["Capacity"]))
    
    x_labels = []
    data = {}
    timeout_threshold = inferred_total_tasks * 6 - 100
    
    for row in raw_data:
        label = f"{row['Capacity']}\n{row['Agents']}"
        if label not in x_labels:
            x_labels.append(label)
            
        h_name = row["Heuristic"]
        if h_name not in data:
            data[h_name] = {}
            
        if row["Makespan"] >= timeout_threshold:
            data[h_name][label] = np.nan
        else:
            data[h_name][label] = row["Makespan"]

    plt.figure(figsize=(12, 6))
    colors = {"Da2p": "#2ca02c", "Cpd": "#ff7f0e", "Ht2a": "#d62728", "CB": "#1f77b4"}
    
    for h_name, makespan_dict in data.items():
        y_values = [makespan_dict.get(label, np.nan) for label in x_labels]
        plt.plot(x_labels, y_values, marker='o', label=h_name, color=colors.get(h_name, "black"), linewidth=2)

    plt.title("Comparison of the Methods by Makespan (Deadlocks Omitted)", pad=30, fontsize=14)
    plt.xlabel("Capacity / Agents")
    plt.ylabel("Makespan")
    plt.grid(True, linestyle='--', alpha=0.6)
    
    plt.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=4, frameon=False, fontsize=10)
    
    plt.tight_layout()
    chart1_path = os.path.join(output_dir, "academic_1_makespan_chart.png")
    plt.savefig(chart1_path, dpi=300)
    plt.close()

    if timeseries_data:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        window = 50 
        for h_name, series in timeseries_data.items():
            if series['throughput']:
                raw_tp = series['throughput']
                smoothed_tp = [sum(raw_tp[max(0, i-window):i+1]) / min(i+1, window) for i in range(len(raw_tp))]
                series_label = f"{h_name}_{ts_agents}_sorting_{ts_cap}"
                ax1.plot(smoothed_tp, label=series_label, color=colors.get(h_name, "black"))
                
        ax1.set_title(f"Throughput at t ({inferred_total_tasks} tasks with freq. {task_freq})")
        ax1.set_xlabel("Timestep")
        ax1.set_ylabel("Tasks Completed")
        ax1.legend()
        
        for h_name, series in timeseries_data.items():
            if series['capacity']:
                series_label = f"{h_name}_{ts_agents}_sorting_{ts_cap}"
                ax2.plot(series['capacity'], label=series_label, color=colors.get(h_name, "black"))
                
        ax2.set_title(f"Average Capacity Usage ({inferred_total_tasks} tasks with freq. {task_freq})")
        ax2.set_xlabel("Timestep")
        ax2.set_ylabel("Capacity")
        ax2.legend()
        
        plt.tight_layout()
        chart2_path = os.path.join(output_dir, "academic_2_timeseries_charts.png")
        plt.savefig(chart2_path, dpi=300)
        plt.close()
    
    print(f"    [SUCCESS] All charts and data saved to the '{output_dir}' directory.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Regenerate academic charts from an existing CSV.")
    parser.add_argument("csv_file", type=str, help="Path to the benchmark CSV file.")
    parser.add_argument("--out", type=str, default=".", help="Output directory for the charts.")
    args = parser.parse_args()

    if os.path.exists(args.csv_file):
        os.makedirs(args.out, exist_ok=True)
        print(f"Generating Makespan chart from {args.csv_file}...")
        
        generate_academic_charts(args.csv_file, timeseries_data=None, output_dir=args.out)
    else:
        print(f"Error: Could not find the file '{args.csv_file}'. Please check the path and try again.")


        # AI