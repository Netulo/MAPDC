import csv
import matplotlib.pyplot as plt

def plot_makespan_from_csv(csv_filename="academic_benchmark_results.csv"):
    data = {"D_a2p": [], "C_pd": [], "H_T2A": []}
    x_labels = []

    # Read the CSV
    with open(csv_filename, mode="r") as file:
        reader = csv.DictReader(file)
        for row in reader:
            heuristic = row["Heuristic"]
            makespan = float(row["Makespan"])
            label = f"{row['Agents']} Ag\nCap {row['Capacity']}"
            
            if label not in x_labels:
                x_labels.append(label)
                
            if heuristic in data:
                data[heuristic].append(makespan)

    # Plot the data
    plt.figure(figsize=(12, 6))
    colors = {"D_a2p": "blue", "C_pd": "orange", "H_T2A": "green"}
    
    for heuristic, makespans in data.items():
        if makespans: # Only plot if we have data for this heuristic
            plt.plot(x_labels, makespans, marker='o', label=heuristic, color=colors[heuristic], linewidth=2)

    plt.title("Agent Capacity and Count vs. Makespan", fontsize=14)
    plt.xlabel("Scenario (Agents & Capacity)", fontsize=12)
    plt.ylabel("Makespan (Timesteps)", fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(title="Task Assignment Method")
    plt.tight_layout()
    
    # Save and show
    plt.savefig("academic_makespan_chart.png", dpi=300)
    print("Graph saved as 'academic_makespan_chart.png'")
    plt.show()

if __name__ == "__main__":
    plot_makespan_from_csv()