import statistics
from collections import defaultdict
import csv

results_filename = ["", "_numba", "_blas"]

for i, res in enumerate(results_filename):
    processed_results = []

    data = defaultdict(lambda: defaultdict(list))

    # Parse results from results.txt and store in data dict
    with open(f"../results/results{res}.txt", "r") as file:
        for line in file:
            N, processes, time = line.strip().split(",")
            N = int(N)
            processes = int(processes)
            time = float(time)

            data[N][processes].append(time)

    # Print data from data dict
    for matrix_size, processes_data in data.items():
        for p, times in processes_data.items():
            print(f"Matrix Size: {matrix_size}, Processes: {p}, Times: {times}")

    # Process data to compute mean, standard deviation, speedup, and Karp-Flatt metric
    for matrix_size in sorted(data.keys()):
        # Result for current matrix size
        matrix_results = []

        for p in sorted(data[matrix_size].keys()):
            times = data[matrix_size][p]

            mean_time = statistics.mean(times)
            standard_deviation = statistics.stdev(times)

            matrix_results.append({
                "N": matrix_size,
                "processes": p,
                "mean": mean_time,
                "std": standard_deviation
            })

        # Compute speedup S(p) = T(1) / T(p)
        T1 = next(result["mean"] for result in matrix_results if result["processes"] == 1)

        for result in matrix_results:
            p = result["processes"]
            speedup = T1 / result["mean"]
            print(f"Speedup S({p}) = {speedup:.4f}")

            # Compute Karp-Flatt metric e(p) = (1/S(p) - 1/p) / (1 - 1/p)
            if p == 1:
                karp_flatt_metric = 0.0
            else:
                karp_flatt_metric = (1/speedup - 1/p) / (1 - 1/p)

            result["speedup"] = speedup
            result["karp_flatt"] = karp_flatt_metric

            processed_results.append(result)

    # Save formated results
    with open(f"../results/processed_results{results_filename[i]}.txt", "w") as file:
        current_N = None

        for result in processed_results:
            # New matrix size section
            if result["N"] != current_N:
                current_N = result["N"]

                file.write("\n")
                file.write("=" * 80 + "\n")
                file.write(f"MATRIX SIZE N = {current_N}\n")
                file.write("=" * 80 + "\n\n")

                file.write(
                    f"{'P':<10}"
                    f"{'Mean(s)':<20}"
                    f"{'Std(s)':<20}"
                    f"{'Speedup':<15}"
                    f"{'Karp-Flatt':<15}\n"
                )
                file.write("-" * 80 + "\n")

            file.write(
                f"{result['processes']:<10}"
                f"{result['mean']:<20.10f}"
                f"{result['std']:<20.10f}"
                f"{result['speedup']:<15.4f}"
                f"{result['karp_flatt']:<15.6f}\n"
            )

    # Save results to CSV
    with open(f"../results/processed_results{results_filename[i]}.csv", "w", newline="") as csvfile:

        writer = csv.writer(csvfile)

        writer.writerow([
            "MatrixSize",
            "Processes",
            "MeanTime",
            "StdDev",
            "Speedup",
            "KarpFlatt"
        ])

        for result in processed_results:

            writer.writerow([
                result["N"],
                result["processes"],
                result["mean"],
                result["std"],
                result["speedup"],
                result["karp_flatt"]
            ])