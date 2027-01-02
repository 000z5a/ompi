/*
 * $COPYRIGHT$
 *
 * Additional copyrights may follow
 *
 * $HEADER$
 * SPDX-License-Identifier: BSD-3-Clause-Open-MPI
 */

/*
 * MPI_SUM of one element with MPI_Fetch_and_op, MPI_Accumulate and
 * MPI_Get_accumulate, for real, complex and integer datatypes.
 *
 * A one-sided component may use a network atomic for these, which adds
 * integers.  It must not do that for any other datatype, including the
 * Fortran names of the C types.
 */

#include <complex.h>
#include <stdio.h>
#include <string.h>

#include <mpi.h>

typedef union {
    float f;
    double d;
    float complex fc;
    long l;
    int i;
    MPI_Aint a;
} value_t;

static int rank, errors = 0;
static MPI_Win win;
static value_t *mem;

static void check(const char *name, const char *call, const char *what, const value_t *got,
                  const value_t *expected, size_t size)
{
    if (0 != memcmp(got, expected, size)) {
        fprintf(stderr, "FAIL: rank %d: %s, %s: wrong %s\n", rank, name, call, what);
        ++errors;
    }
}

/* Rank 1 adds "add" to "start" in the window of rank 0. */
static void run(const char *name, MPI_Datatype type, size_t size, value_t start, value_t add,
                value_t sum)
{
    static const char *calls[] = {"MPI_Fetch_and_op", "MPI_Accumulate", "MPI_Get_accumulate"};
    int type_size = 0;

    /* Without Fortran support, the Fortran datatypes are not available. */
    if (MPI_DATATYPE_NULL == type || MPI_SUCCESS != MPI_Type_size(type, &type_size)
        || (size_t) type_size != size) {
        if (0 == rank) {
            printf("SKIP: %s\n", name);
        }
        return;
    }

    for (int i = 0; i < 3; ++i) {
        value_t old = start;

        if (0 == rank) {
            MPI_Win_lock(MPI_LOCK_EXCLUSIVE, 0, 0, win);
            *mem = start;
            MPI_Win_unlock(0, win);
        }
        MPI_Barrier(MPI_COMM_WORLD);
        if (1 == rank) {
            MPI_Win_lock(MPI_LOCK_SHARED, 0, 0, win);
            if (0 == i) {
                memset(&old, 0, sizeof(old));
                MPI_Fetch_and_op(&add, &old, type, 0, 0, MPI_SUM, win);
            } else if (1 == i) {
                MPI_Accumulate(&add, 1, type, 0, 0, 1, type, MPI_SUM, win);
            } else {
                memset(&old, 0, sizeof(old));
                MPI_Get_accumulate(&add, 1, type, &old, 1, type, 0, 0, 1, type, MPI_SUM, win);
            }
            MPI_Win_unlock(0, win);
            check(name, calls[i], "result", &old, &start, size);
        }
        MPI_Barrier(MPI_COMM_WORLD);
        if (0 == rank) {
            MPI_Win_lock(MPI_LOCK_SHARED, 0, 0, win);
            check(name, calls[i], "sum", mem, &sum, size);
            MPI_Win_unlock(0, win);
        }
    }
}

#define RUN(type, field, a, b)                                                            \
    run(#type, type, sizeof(((value_t *) 0)->field), (value_t){.field = (a)},             \
        (value_t){.field = (b)}, (value_t){.field = (a) + (b)})

int main(int argc, char *argv[])
{
    int size;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size < 2) {
        fprintf(stderr, "This test needs at least 2 processes\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    MPI_Win_allocate(sizeof(value_t), 1, MPI_INFO_NULL, MPI_COMM_WORLD, &mem, &win);

    /* All of these values and sums are exact. */
    RUN(MPI_LONG, l, 1000, 24);
    RUN(MPI_INT, i, 1000, 24);
    RUN(MPI_AINT, a, 1000, 24);
    RUN(MPI_FLOAT, f, 1.0f, 1.5f);
    RUN(MPI_DOUBLE, d, 1.0, 1.5);
    RUN(MPI_C_FLOAT_COMPLEX, fc, 1.0f + 2.0f * I, 1.5f + 0.25f * I);
    RUN(MPI_REAL, f, 1.0f, 1.5f);
    RUN(MPI_REAL4, f, 1.0f, 1.5f);
    RUN(MPI_REAL8, d, 1.0, 1.5);
    RUN(MPI_DOUBLE_PRECISION, d, 1.0, 1.5);
    RUN(MPI_COMPLEX, fc, 1.0f + 2.0f * I, 1.5f + 0.25f * I);

    MPI_Win_free(&win);

    MPI_Allreduce(MPI_IN_PLACE, &errors, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if (0 == rank) {
        printf("%s\n", 0 == errors ? "PASS" : "FAILED");
    }
    MPI_Finalize();
    return 0 != errors;
}
