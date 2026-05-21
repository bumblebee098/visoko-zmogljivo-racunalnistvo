import subprocess

PROCESS_COUNTS = [1, 2, 4, 8, 16]
MATRIX_SIZES = [512, 1024, 2048, 4096]
RUNS = 10

subprocess.run(["mpicc", "matrix_multiplication.c", "-o", "matrix_multiplication"])

with open("../results/results.txt", "w") as file:
    for matrix_size in MATRIX_SIZES:
        print(f"\n===== MATRIX SIZE {matrix_size} =====")
        matrix_size_results = []

        for p in PROCESS_COUNTS:
            print(f"Running benchmarks for {p} processes on N={matrix_size}...")

            # Warm-up run (not measured)
            subprocess.run(["mpirun", "-np", str(p), "./matrix_multiplication", str(matrix_size)], stdout=subprocess.DEVNULL)

            for run in range(RUNS):
                cmd = ["mpirun", "-np", str(p), "./matrix_multiplication", str(matrix_size)]

                output = subprocess.check_output(cmd).decode().strip()
                print(f"Run {run + 1}/{RUNS}: {output}")
                file.write(output + "\n")
