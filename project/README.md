# Matrix Multiplication with MPI 1D Partitioning

## 1. Introduction

The goal of this project was to implement matrix multiplication in the C programming language using MPI. The implementation uses one-dimensional row-wise partitioning strategy, where matrix A is divided among processes by rows, while the entire matrix B is broadcast to all processes.

The project also includes a performance analysis using multiple processes and matrix sizes. Execution times were measured repeatedly in order to compute metrics, such as mean execution time, standard deviation, speedup, and the Karp-Flatt metric.

The structure of the project is as follows:

```
project/
│
├── graphs/
│   ├── execution_time_vs_processes.png
│   ├── speedup_vs_processes.png
│   └── karp_flatt_vs_processes.png
│
├── results/
│   ├── results.txt
│   ├── processed_results.csv
│   └── processed_results.txt
│
├── scripts/
│   ├── benchmark.py
│   ├── matrix_multiplication.c
│   ├── results_parser.py
│   └── plot_results.py
│
└── README.md
```

## 2. Instructions For Running The Code

1. Requirements

The project requires:

- C compiler with MPI support (`mpicc`)
- Python 3
- Paython packages: `matplotlib`, `pandas`

Python packages can be installed using `pip install matplotlib pandas`.

2. Run `python3 benchmark.py`

The benchamrk script automatically:
- compiles the `matrix_multiplication.c` program
- executes the program multiple (10) times
    - tests multiple matrix sizes (512, 1024, 2048)
    - tests multiple process counts (1, 2, 4, 8, 16)
- stores benchmark results in `results/results.txt`

3. Run `python3 results_parser.py`

Script parses the raw benchmark results and:
- computes mean execution time,
- computes standard deviation
- computes speedup
- computes Karp-Flatt metric
- exports formated results to:
    - `results/processes_results.txt` for easier reading
    - `results/processes_results.csv` for graph generation


4. Run `python3 plot_results.py`

The plotting scripts generates:
- execution time graph
- speedup graph
- Karp-Flatt metic graph
- stores the graphs in the `/graphs` folder

## 3. Parallelization Strategy

The implementation in `matrix_multiplication.c` uses one-dimensional (1D) row-wise partitioning strategy. Program performs multiplication of two squared matrices:

𝐶 = 𝐴 × 𝐵

The computational complexity of naive matrix multiplication is 𝑂(𝑁³).

Matrix A is divided among MPI processes by rows. Each process recieves a subset of rows from matrix A using `MPI_Scatter`. Matrix B is distributed to every process in full, using `MPI_Bcast`. Each process computes its local portion of the matrix C independently. After computation, all partial results are gathered on the root process using `MPI_Gather`.

The strategy was to implement an even balance workload distribution when the matrix size is divisible by the number of processes.

## 4. Benchmark Methodology

Performance measurements were performed using matrix sizes: `N = {512, 1024, 2048}` and the program was executed using `{1, 2, 4, 8, 16}` MPI processes.

Each benchmark configuration was executed 10 times in order to reduce the influence of random system fluctuations and operating system scheduling effects. Before each measured run we performed one warm-up run that was not measured.

For every configuration we calculated:
- mean execution time
- standard deviation
- speedup
- Karp-Flatt metric

Benchmarks were runwithout any compiler flags.

The benchmarks were run on the following operating system and hardware:

- CPU: Intel(R) Core(TM) i9-14900K, with Turbo Boost disabled
- Physical cores: 16 efficiency cores (3.2 GHz), 8 performance cores (2.4 GHz)
- RAM: 96 GB
- Operating System: Arch Linux
- MPI implementation: OpenMPI 5.0.10
- Compiler: gcc 16.1.1

## 5. Results and Performance Analysis

### 5.1 Performance Results

#### Matrix Size N = 512

| Processes (P) | Mean Time (s) |  Std Dev (s) | Speedup | Karp-Flatt |
| ------------- | ------------: | -----------: | ------: | ---------: |
| 1             |  0.5678965141 | 0.0057668977 |  1.0000 |   0.000000 |
| 2             |  0.2988945436 | 0.0037991337 |  1.9000 |   0.052637 |
| 4             |  0.1565380828 | 0.0012774050 |  3.6278 |   0.034194 |
| 8             |  0.0830671967 | 0.0011647016 |  6.8366 |   0.024311 |
| 16            |  0.0522124835 | 0.0012935065 | 10.8766 |   0.031403 |

---

#### Matrix Size N = 1024

| Processes (P) | Mean Time (s) |  Std Dev (s) | Speedup | Karp-Flatt |
| ------------- | ------------: | -----------: | ------: | ---------: |
| 1             |  5.1052633763 | 0.0138591748 |  1.0000 |   0.000000 |
| 2             |  2.6508931241 | 0.0084215420 |  1.9259 |   0.038494 |
| 4             |  1.4534016134 | 0.0564082235 |  3.5126 |   0.046249 |
| 8             |  0.8480613804 | 0.0143040428 |  6.0199 |   0.046989 |
| 16            |  0.6247313104 | 0.0061828866 |  8.1719 |   0.063861 |

---

#### Matrix Size N = 2048

| Processes (P) | Mean Time (s) |  Std Dev (s) | Speedup | Karp-Flatt |
| ------------- | ------------: | -----------: | ------: | ---------: |
| 1             | 63.1810495394 | 9.5775205103 |  1.0000 |   0.000000 |
| 2             | 45.8525908094 | 1.0943504178 |  1.3779 |   0.451467 |
| 4             | 26.5095238198 | 0.3359808351 |  2.3833 |   0.226107 |
| 8             | 14.4737208914 | 0.1579269351 |  4.3652 |   0.118952 |
| 16            |  8.6756089161 | 0.4399268052 |  7.2826 |   0.079801 |


### 5.2. Execution Time Analysis

The first graph shows the relation between execution time and the number of MPI processes for different matrix sizes.

![img1](graphs/execution_time_vs_processes.png)

The results show that the number of processes significantly reduces the total execution time of the matrix multiplication algorithm. This confirms, that the implemented parallelization successfully distributes the computational workload across multiple processes.

For smaller matrix sizes, such as N = 512 and N = 1024, the execution time decreases almost proportionately with the number of processes. This indicates a relatively efficient parallel execution with low communication overhead.

With larger matrix size N = 2048, the reduction in execution time becomes less efficient at higher process counts. Runtime still decreases significantly, however the scaling factor deviates from ideal performance. This is primarily caused by increased communication overhead, synchronization costs, and memory subsystem limitations.

In the implementation `matrix_multiplication.c` we use `MPI_Scatter`, `MPI_Bcast`, `MPI_Gather`, and `MPI_Barrier` which introduce additional communication costs that increase with the number of processes. When the process count increases this also increases the amount of synchronization between the processes, which causes some processes to wait for others before continuing with communication or computation.

Another notable factor is memory access behaviours. The implemented matrix multiplication algorithm uses a standard triple nested loop, which is not cache optimized. Matrix B is accessed column wise, which increases memory bandwidth. This becomes significantly more noticeable for larger matrices, such as N = 2048.

As can be seen in `results.txt`, the measurements for N = 2048 also exhibited noticeable larger standar deviation compared to smaller matrices. This indicates unstable runtime behaviours, which is likely caused by cache misses, OS scheduling effects, or memory bandwidth saturation during long-running executions.

### 5.3. Speedup Analysis

The second graph shows the measured speedup for different matrix sizes and process counts, as well as the ideal linear speedup.

![img1](graphs/speedup_vs_processes.png)

The results demonstrate that the implementation achieves a substantial speedup as the number of processes increases. We see that:

- N = 512 achieved a maximum speedup of 10.8766 using 16 processes
- N = 1024 achieved 8.1719
- N = 2048 achieved 7.2826

Although the speedup improves with additional process, the measured values remain below the ideal linear speedup. This deviation occurs because parallel execution introduces communication and synchronization overhead that does not exist in serial execution.

As the number of processes increases, the communication operations become more costly. Broadcasting matrix B and gathering the final result matrix C requires additional communication (wait) time, which reduces the overall efficiency.

The graph also shows that increasing the process count (for example from 8 to 16 processes) provides smaller performance improvements compared to lower process counts. This is expected behaviour, because communication overhead and synchronization costs become increasingly significant compared to computation time.

### 5.4. Karp-Flatt Metric Analysis

The third graph shows the Karp-Flatt metric for different matrix sizes and process counts.

![img1](graphs/karp_flatt_vs_processes.png)

The Karp-Flatt metric estimates the serial fraction and communication overhead of a parallel program. Lower values indicate better parallel scalability and smaller overhead, while larger values indicate increasing communication or sequential bottlenecks.

For smaller matrix sizes (N = 512 and N = 1024), the Karp-Flatt metric remains relatively low, mostly between 0.02 and 0.06. This values indicate a relatively efficient parallel execution with limited communication overhead.

For largest matrix size (N = 2048), the Karp-Flatt metric increases significantly, especially at lower process counts. The value of 2 processes reached approximately 0.45, which indicates a substantial non-parallel overhead.

The graph shows that communication overhead, synchronization costs, and inefficiently accessing memory becomes more and more important for large problem sizes. Since matrix B must be broadcast to all processes and the matrix C must be gathered back to the root process, communication overhead grows as matrix size increases.

The graph also shows that scalability is influenced by hardware limitations such as cache efficiency and memory bandwidth.

The workload distribution remained balanced because the matrix was evenly partitioned between processes. Since matrix size was always divisible by the number of processes, each process recieved the same number of rows. Therefore, significant load imbalance was not noted in this implementation.

## 6. Conclusion

This project implemented parallel matrix multiplication using MPI and one-dimensional row-wise partitioning.

The implementation demonstrated significant performance improvements compared to sequential execution. Increasing the number of processes reduced execution time and improved overall speedup.

We showed that scalability was limited by communication overhead, synchronization, and memory subsystem limitations. And the Karp-Flatt metric confirmed the existence of non-parallel overhead that increased for larger problem sizes and higher process counts.