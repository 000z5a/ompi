/*
 * Copyright (c) 2026      Dezhen Lu.  All rights reserved.
 * $COPYRIGHT$
 *
 * Additional copyrights may follow
 *
 * $HEADER$
 * SPDX-License-Identifier: BSD-3-Clause-Open-MPI
 *
 * Reductions with a non-commutative operation have to combine the data in
 * rank order, also with an algorithm that was chosen by the user (or by a
 * rules file) for all operations.  The operation is the product of 2x2
 * matrices.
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
    unsigned a[4];
} mat_t;

static void mult(void *in, void *inout, int *len, MPI_Datatype *type)
{
    mat_t *x = in, *y = inout;
    (void) type;
    for (int i = 0; i < *len; ++i) {
        mat_t r = {{x[i].a[0] * y[i].a[0] + x[i].a[1] * y[i].a[2],
                    x[i].a[0] * y[i].a[1] + x[i].a[1] * y[i].a[3],
                    x[i].a[2] * y[i].a[0] + x[i].a[3] * y[i].a[2],
                    x[i].a[2] * y[i].a[1] + x[i].a[3] * y[i].a[3]}};
        y[i] = r;
    }
}

/* element i of rank r; the matrices of two ranks do not commute */
static mat_t input(int r, int i)
{
    mat_t m = {{r + 2, i % 97 + 1, 1, 3 * r + i % 31}};
    return m;
}

/* number of the count elements that differ from the product over the ranks,
 * where element 0 of the result is element first of the input */
static long wrong(const mat_t *res, int count, int first)
{
    long bad = 0;
    int one = 1;
    for (int i = 0; i < count; ++i) {
        mat_t e = input(size - 1, first + i);
        for (int r = size - 2; r >= 0; --r) {
            mat_t m = input(r, first + i);
            mult(&m, &e, &one, NULL);
        }
        bad += (0 != memcmp(&e, &res[i], sizeof(e)));
    }
    return bad;
}

int main(int argc, char *argv[])
{
    static const int counts[] = {1, 7, 1000, 20000};
    MPI_Datatype type;
    MPI_Op op;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Type_contiguous(4, MPI_UNSIGNED, &type);
    MPI_Type_commit(&type);
    MPI_Op_create(mult, 0, &op);

    for (int c = 0; c < 4; ++c) {
        int n = counts[c];
        int *rcounts = xcalloc(size, sizeof(int));
        mat_t *in = xcalloc((size_t) n * size, sizeof(mat_t));
        mat_t *out = xcalloc((size_t) n * size, sizeof(mat_t));

        for (int i = 0; i < n * size; ++i) {
            in[i] = input(rank, i);
        }
        for (int r = 0; r < size; ++r) {
            rcounts[r] = n;
        }

        for (int root = 0; root < size; root += (size > 1 ? size - 1 : 1)) {
            MPI_Reduce(in, out, n, type, op, root, MPI_COMM_WORLD);
            check("MPI_Reduce", n, rank == root ? wrong(out, n, 0) : 0);
        }
        MPI_Allreduce(in, out, n, type, op, MPI_COMM_WORLD);
        check("MPI_Allreduce", n, wrong(out, n, 0));
        MPI_Reduce_scatter(in, out, rcounts, type, op, MPI_COMM_WORLD);
        check("MPI_Reduce_scatter", n, wrong(out, n, n * rank));

        free(rcounts);
        free(in);
        free(out);
    }

    MPI_Op_free(&op);
    MPI_Type_free(&type);

    MPI_Allreduce(MPI_IN_PLACE, &failures, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if (0 == rank && 0 == failures) {
        printf("coll_forced_order: passed\n");
    }
    MPI_Finalize();
    return 0 == failures ? 0 : 1;
}
