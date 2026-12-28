/*
 * Copyright (c) 2026      Dezhen Lu.  All rights reserved.
 * $COPYRIGHT$
 *
 * Additional copyrights may follow
 *
 * $HEADER$
 * SPDX-License-Identifier: BSD-3-Clause-Open-MPI
 *
 * MPI_Gather where each process sends the columns of a matrix, one element
 * of the send datatype for each column.  The columns are next to each other,
 * so the elements of the datatype interleave in memory, and an algorithm that
 * forwards data for other processes must not store it with this datatype.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <mpi.h>

static int rank, size;
static int failures = 0;

static void check(const char *name, int count, long wrong)
{
    if (0 != wrong) {
        fprintf(stderr, "FAIL: rank %d of %d: %s, count %d: %ld wrong\n", rank,
                size, name, count, wrong);
        ++failures;
    }
}

static void *xcalloc(size_t n, size_t s)
{
    void *p = calloc(n, s);
    if (NULL == p) {
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    return p;
}

#define ROWS 4

static int value(int r, int row, int col)
{
    return 1000000 * (r + 1) + 1000 * row + col;
}

/* gather count columns from every process; root gets them column by column */
static void test_gather(int count, int root)
{
    int *matrix = xcalloc((size_t) ROWS * count, sizeof(int));
    int *result = xcalloc((size_t) ROWS * count * size, sizeof(int));
    MPI_Datatype vector, column;
    long wrong = 0;

    MPI_Type_vector(ROWS, 1, count, MPI_INT, &vector);
    MPI_Type_create_resized(vector, 0, sizeof(int), &column);
    MPI_Type_commit(&column);
    MPI_Type_free(&vector);

    for (int row = 0; row < ROWS; ++row) {
        for (int col = 0; col < count; ++col) {
            matrix[row * count + col] = value(rank, row, col);
        }
    }

    MPI_Gather(matrix, count, column, result, ROWS * count, MPI_INT, root,
               MPI_COMM_WORLD);

    for (int i = 0; i < ROWS * count * size && rank == root; ++i) {
        int in_block = i % (ROWS * count);
        wrong += (result[i] != value(i / (ROWS * count), in_block % ROWS,
                                     in_block / ROWS));
    }
    check("MPI_Gather", count, wrong);

    MPI_Type_free(&column);
    free(matrix);
    free(result);
}

int main(int argc, char *argv[])
{
    static const int counts[] = {1, 2, 10, 100, 900};

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    for (int c = 0; c < 5; ++c) {
        for (int root = 0; root < size; ++root) {
            test_gather(counts[c], root);
        }
    }

    MPI_Allreduce(MPI_IN_PLACE, &failures, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if (0 == rank && 0 == failures) {
        printf("gather_columns: passed\n");
    }
    MPI_Finalize();
    return 0 == failures ? 0 : 1;
}
