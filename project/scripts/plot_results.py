# pip install matplotlib pandas
import matplotlib.pyplot as plt
import pandas as pd

# Load processed results
results_df = pd.read_csv("../results/processed_results.csv")

# Get unique matrix sizes
matrix_sizes = results_df["MatrixSize"].unique()

# Execution Time vs Processes
plt.figure(figsize=(12, 6))
for N in matrix_sizes:
    subset = results_df[results_df["MatrixSize"] == N]
    subset = subset.sort_values("Processes")
    plt.plot(subset["Processes"], subset["MeanTime"], label=f"N={N}", marker="o")

plt.xlabel("Processes")
plt.ylabel("Execution Time (s)")
plt.title("Execution Time vs Processes")
plt.xticks(results_df["Processes"].unique())
plt.legend()
plt.grid(True)
plt.savefig(f"../graphs/execution_time_vs_processes.png")
plt.close()

# Speedup vs Processes
plt.figure(figsize=(12, 6))
for N in matrix_sizes:
    subset = results_df[results_df["MatrixSize"] == N]
    subset = subset.sort_values("Processes")
    plt.plot(subset["Processes"], subset["Speedup"], label=f"N={N}", marker="o")

# Ideal speedup line
processes = sorted(results_df["Processes"].unique())
plt.plot(processes, processes, linestyle="--", label="Ideal Speedup")

plt.xlabel("Processes")
plt.ylabel("Speedup")
plt.title("Speedup vs Processes")
plt.xticks(processes)
plt.legend()
plt.grid(True)
plt.savefig(f"../graphs/speedup_vs_processes.png")
plt.close()

# Karp-Flatt Metric vs Processes
plt.figure(figsize=(12, 6))
for N in matrix_sizes:
    subset = results_df[results_df["MatrixSize"] == N]
    subset = subset.sort_values("Processes")
    plt.plot(subset["Processes"], subset["KarpFlatt"], label=f"N={N}", marker="o")

plt.xlabel("Processes")
plt.ylabel("Karp-Flatt Metric")
plt.title("Karp-Flatt Metric vs Processes")
plt.xticks(results_df["Processes"].unique())
plt.legend()
plt.grid(True)
plt.savefig(f"../graphs/karp_flatt_vs_processes.png")
plt.close()
