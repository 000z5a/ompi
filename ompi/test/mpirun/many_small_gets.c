/*
 * Copyright (c) 2026      Dezhen Lu.  All rights reserved.
 * $COPYRIGHT$
 *
 * Additional copyrights may follow
 *
 * $HEADER$
 *
 * Transpose a remote matrix with a single MPI_Get.  Each element needs an
 * operation of its own, which is far more than a network can have
 * outstanding.  The one-sided component must wait for resources instead of
 * raising an error.
 */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define N      1000
#define EPOCHS 20

int main(int argc, char *argv[])
{
    int rank, size;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (2 != size) {
        fprintf(stderr, "ERROR: this test requires exactly 2 ranks\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int *buf = malloc(N * N * sizeof(int));
    int *result = calloc(N * N, sizeof(int));
    MPI_Datatype column, transposed;
    MPI_Win win;

    for (int i = 0; i < N * N; ++i) {
        buf[i] = i + 1;
    }
    MPI_Type_vector(N, 1, N, MPI_INT, &column);
    MPI_Type_create_hvector(N, 1, sizeof(int), column, &transposed);
    MPI_Type_commit(&transposed);
    MPI_Win_create(buf, N * N * sizeof(int), sizeof(int), MPI_INFO_NULL, MPI_COMM_WORLD, &win);

    MPI_Win_fence(0, win);
    for (int epoch = 0; epoch < EPOCHS; ++epoch) {
        if (0 == rank) {
            memset(result, 0, N * N * sizeof(int));
            MPI_Get(result, N * N, MPI_INT, 1, 0, 1, transposed, win);
        }
        MPI_Win_fence(0, win);

        for (int i = 0; 0 == rank && i < N * N; ++i) {
            int expected = (i % N) * N + i / N + 1;
            if (expected != result[i]) {
                fprintf(stderr, "ERROR: element %d is %d, expected %d\n", i, result[i], expected);
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
        }
    }
    if (0 == rank) {
        printf("many small gets: PASSED\n");
    }

    MPI_Win_free(&win);
    MPI_Type_free(&transposed);
    MPI_Type_free(&column);
    free(result);
    free(buf);
    MPI_Finalize();
    return 0;
}
