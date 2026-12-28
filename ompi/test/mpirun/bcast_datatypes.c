/*
 * Copyright (c) 2026      Dezhen Lu.  All rights reserved.
 * $COPYRIGHT$
 *
 * Additional copyrights may follow
 *
 * $HEADER$
 * SPDX-License-Identifier: BSD-3-Clause-Open-MPI
 *
 * MPI_Bcast where the datatypes have gaps, or differ between the ranks.
 * Only the type signatures have to match (MPI-5.0 section 6.4), so a
 * component must not pick its algorithm from the datatype of one rank.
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

/* The same 2 * count ints: described as ints, or as pairs with a gap.
 * strided tells for each rank which one it uses. */
static void test_ints(const char *name, int count, int root, int strided)
{
    int n = 2 * count, step = strided ? 2 : 1;
    int *buf = xcalloc(2 * n, sizeof(int));
    MPI_Datatype type = MPI_INT;
    long wrong = 0;

    if (strided) {
        MPI_Type_vector(count, 1, 2, MPI_INT, &type);
        MPI_Type_commit(&type);
    }
    for (int i = 0; i < 2 * n; ++i) {
        buf[i] = -1;
    }
    for (int i = 0; i < n && rank == root; ++i) {
        buf[i * step] = i;
    }

    /* two of the vectors are not adjacent: broadcast them one by one */
    if (strided) {
        MPI_Bcast(buf, 1, type, root, MPI_COMM_WORLD);
        MPI_Bcast(buf + n, 1, type, root, MPI_COMM_WORLD);
        MPI_Type_free(&type);
    } else {
        MPI_Bcast(buf, count, type, root, MPI_COMM_WORLD);
        MPI_Bcast(buf + count, count, type, root, MPI_COMM_WORLD);
    }

    for (int i = 0; i < n; ++i) {
        wrong += (buf[i * step] != i);
        /* the gaps must be left alone */
        wrong += (strided && buf[i * step + 1] != -1);
    }
    check(name, count, wrong);
    free(buf);
}

static void test_pairs(int count, int root)
{
    pair_t *buf = xcalloc(count, sizeof(pair_t));
    long wrong = 0;

    for (int i = 0; i < count && rank == root; ++i) {
        buf[i].val = i + 0.5;
        buf[i].loc = i + 1;
    }
    MPI_Bcast(buf, count, MPI_DOUBLE_INT, root, MPI_COMM_WORLD);
    for (int i = 0; i < count; ++i) {
        wrong += (buf[i].val != i + 0.5 || buf[i].loc != i + 1);
    }
    check("MPI_DOUBLE_INT", count, wrong);
    free(buf);
}

int main(int argc, char *argv[])
{
    static const int counts[] = {1, 5, 700, 20000};
    MPI_Datatype empty;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    for (int c = 0; c < 4; ++c) {
        int n = counts[c];
        for (int root = 0; root < size; root += (size > 1 ? size - 1 : 1)) {
            test_pairs(n, root);
            test_ints("same datatype with gaps", n, root, 1);
            test_ints("gaps on the root only", n, root, rank == root);
            test_ints("gaps on the other ranks", n, root, rank != root);
        }
    }

    /* no data at all, described in two ways */
    MPI_Type_contiguous(0, MPI_INT, &empty);
    MPI_Type_commit(&empty);
    MPI_Bcast(NULL, 0 == rank ? 0 : 1, 0 == rank ? MPI_INT : empty, 0,
              MPI_COMM_WORLD);
    MPI_Type_free(&empty);

    MPI_Allreduce(MPI_IN_PLACE, &failures, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if (0 == rank && 0 == failures) {
        printf("bcast_datatypes: passed\n");
    }
    MPI_Finalize();
    return 0 == failures ? 0 : 1;
}
