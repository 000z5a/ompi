/*
 * Copyright (c) 2026      Dezhen Lu.  All rights reserved.
 * $COPYRIGHT$
 *
 * Additional copyrights may follow
 *
 * $HEADER$
 * SPDX-License-Identifier: BSD-3-Clause-Open-MPI
 *
 * MPI_MAXLOC and MPI_MINLOC on MPI_DOUBLE_INT, which is a predefined
 * datatype with a gap at its end: its extent is larger than its size.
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

typedef struct {
    double val;
    int loc;
} pair_t;

/* the value of element i is largest on rank (size - 1 - i) mod size, and
 * smallest on rank -i mod size */
static long wrong(const pair_t *res, int count, double val, int shift)
{
    long bad = 0;
    for (int i = 0; i < count; ++i) {
        bad += (res[i].val != val || (res[i].loc + i) % size != shift);
    }
    return bad;
}

int main(int argc, char *argv[])
{
    static const int counts[] = {1, 5, 700, 20000};

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    for (int c = 0; c < 4; ++c) {
        int n = counts[c];
        pair_t *in = xcalloc(n, sizeof(pair_t));
        pair_t *out = xcalloc(n, sizeof(pair_t));

        for (int i = 0; i < n; ++i) {
            in[i].val = (rank + i) % size;
            in[i].loc = rank;
        }

        MPI_Allreduce(in, out, n, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD);
        check("MPI_Allreduce, MPI_MAXLOC", n, wrong(out, n, size - 1, size - 1));
        MPI_Allreduce(in, out, n, MPI_DOUBLE_INT, MPI_MINLOC, MPI_COMM_WORLD);
        check("MPI_Allreduce, MPI_MINLOC", n, wrong(out, n, 0, 0));
        MPI_Reduce(in, out, n, MPI_DOUBLE_INT, MPI_MAXLOC, 0, MPI_COMM_WORLD);
        check("MPI_Reduce, MPI_MAXLOC", n,
              0 == rank ? wrong(out, n, size - 1, size - 1) : 0);

        free(in);
        free(out);
    }

    MPI_Allreduce(MPI_IN_PLACE, &failures, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if (0 == rank && 0 == failures) {
        printf("reduce_pair_types: passed\n");
    }
    MPI_Finalize();
    return 0 == failures ? 0 : 1;
}
