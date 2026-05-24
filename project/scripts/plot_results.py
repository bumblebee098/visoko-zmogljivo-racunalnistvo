# pip install matplotlib pandas
import matplotlib.pyplot as plt
import pandas as pd

results_filename = ["", "_numba", "_blas"]

for i, res in enumerate(results_filename):
    # Load processed results
    results_df = pd.read_csv(f"../results/processed_results{res}.csv")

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
    plt.title(f"Execution Time vs Processes {res[1:]}")
    plt.xticks(results_df["Processes"].unique())
    plt.legend()
    plt.grid(True)
    plt.savefig(f"../graphs/execution_time_vs_processes{res}.png")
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
    plt.title(f"Speedup vs Processes {res[1:]}")
    plt.xticks(processes)
    plt.legend()
    plt.grid(True)
    plt.savefig(f"../graphs/speedup_vs_processes{res}.png")
    plt.close()

    # Karp-Flatt Metric vs Processes
    plt.figure(figsize=(12, 6))
    for N in matrix_sizes:
        subset = results_df[results_df["MatrixSize"] == N]
        subset = subset.sort_values("Processes")
        plt.plot(subset["Processes"], subset["KarpFlatt"], label=f"N={N}", marker="o")

    plt.xlabel("Processes")
    plt.ylabel("Karp-Flatt Metric")
    plt.title(f"Karp-Flatt Metric vs Processes {res[1:]}")
    plt.xticks(results_df["Processes"].unique())
    plt.legend()
    plt.grid(True)
    plt.savefig(f"../graphs/karp_flatt_vs_processes{res}.png")
    plt.close()
