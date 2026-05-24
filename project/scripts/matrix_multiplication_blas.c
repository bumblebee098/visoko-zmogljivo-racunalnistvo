#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <cblas.h>

void initialize_matrix(double* matrix, int rows, int cols) {
    for (int i = 0; i < rows * cols; i++) {
        matrix[i] = rand() % 10000;
    }
}

int main(int argc, char** argv) {
    double *A = NULL;
    double *B = NULL;
    double *C = NULL;
    double *A_rows = NULL;
    double *C_rows = NULL;
    double start_time, end_time, local_time_elapsed, global_time_elapsed;
    int rank, size, N;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc != 2) {
        if (rank == 0) {
            fprintf(stderr, "Usage: %s <matrix_size>\n", argv[0]);
        }
        MPI_Finalize();
        return 1;
    }

    N = atoi(argv[1]);

    // Check: Matrix size must be divisible by the number of processes
    if (N % size != 0) {
        if (rank == 0) {
            fprintf(stderr, "Matrix size N must be divisible by the number of processes.\n");
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    int rows_per_process = N / size;

    // Initialize local matrices for each process
    A_rows = (double*)malloc(rows_per_process * N * sizeof(double)); // Allocate memory for the local matrix (basically one row of A per process)
    C_rows = (double*)malloc(rows_per_process * N * sizeof(double));
    B = (double*)malloc(N * N * sizeof(double));

    if (rank == 0) {
        // Initialize the matrices A, B, and C
        A = (double*)malloc(N * N * sizeof(double));
        C = (double*)malloc(N * N * sizeof(double));
        
        // Initialize the matrices with random values
        srand(time(NULL));  // Seed the random number generator
        initialize_matrix(A, N, N);
        initialize_matrix(B, N, N);
    }

    MPI_Barrier(MPI_COMM_WORLD);

    start_time = MPI_Wtime();

    // Scatter the rows of A to all processes
    MPI_Scatter(A, rows_per_process * N, MPI_DOUBLE, A_rows, rows_per_process * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // broadcast matrix B to all processes
    MPI_Bcast(B, N * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // BLAS matrix multiplication
    // C_rows = A_rows × B
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
        rows_per_process, // rows of A_rows
        N,                // cols of B
        N,                // shared dimension
        1.0, A_rows, N, B, N, 0.0, C_rows, N
    );

    // Use MPI_Gather to collect the results back to the root process
    MPI_Gather(C_rows, rows_per_process * N, MPI_DOUBLE, C, rows_per_process * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    end_time = MPI_Wtime();
    local_time_elapsed = end_time - start_time;

    MPI_Reduce(&local_time_elapsed, &global_time_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    // Print the time elapsed
    if (rank == 0) {
        printf("%d,%d,%.10f\n", N, size, global_time_elapsed);
    }

    MPI_Finalize();

    if (rank == 0) {
        free(A);
        free(C);
    }
    free(A_rows);
    free(C_rows);
    free(B);

    return 0;
}