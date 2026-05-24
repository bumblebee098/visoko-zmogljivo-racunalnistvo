from mpi4py import MPI
import numpy as np
from numba import njit
import sys
import time


@njit
def matrix_multiplication(A_rows, B, C_rows, rows, N):
    for i in range(rows):
        for j in range(N):
            C_rows[i, j] = 0.0
            
    for i in range(rows):
        for k in range(N):
            a = A_rows[i, k]
            for j in range(N):
                C_rows[i, j] += a * B[k, j]


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    if len(sys.argv) != 2:
        if rank == 0:
            print("Usage: python3 matrix_multiplication_numba.py <matrix_size>")
        sys.exit(1)

    N = int(sys.argv[1])

    if N % size != 0:
        if rank == 0:
            print("Matrix size N must be divisible by number of processes.")
        sys.exit(1)

    rows_per_process = N // size

    # Initialize matrices
    A_rows = np.empty((rows_per_process, N), dtype=np.float64)
    C_rows = np.empty((rows_per_process, N), dtype=np.float64)
    B = np.empty((N, N), dtype=np.float64)

    if rank == 0:
        A = np.random.randint(0, 10000, size=(N, N)).astype(np.float64)
        B[:] = np.random.randint(0, 10000, size=(N, N)).astype(np.float64).astype(np.float64)
        C = np.empty((N, N), dtype=np.float64)
    else:
        A = None
        C = None

    # Synchronize before timing
    comm.Barrier()

    start_time = time.time()

    # Scatter rows of A
    comm.Scatter(A, A_rows, root=0)

    # Broadcast B
    comm.Bcast(B, root=0)

    # Local multiplication
    matrix_multiplication(A_rows, B, C_rows, rows_per_process, N)

    # Gather results
    comm.Gather(C_rows, C, root=0)

    # Synchronize after computation
    comm.Barrier()

    end_time = time.time()

    local_elapsed = end_time - start_time

    global_elapsed = comm.reduce(local_elapsed, op=MPI.MAX, root=0)

    if rank == 0:
        print(f"{N},{size},{global_elapsed:.10f}")


if __name__ == "__main__":
    main()