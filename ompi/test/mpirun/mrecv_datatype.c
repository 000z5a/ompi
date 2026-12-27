/*
 * Copyright (c) 2026      Dezhen Lu.  All rights reserved.
 * $COPYRIGHT$
 *
 * Additional copyrights may follow
 *
 * $HEADER$
 *
 * Receive a message with a non-contiguous datatype through each of the
 * matched-probe calls.  The transport may receive into a temporary
 * buffer, which must be unpacked into the user's buffer just as it is
 * for MPI_Recv.
 */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

static const char *names[] = {"MPI_Recv", "MPI_Mprobe + MPI_Mrecv", "MPI_Mprobe + MPI_Imrecv",
                              "MPI_Improbe + MPI_Mrecv"};

int main(int argc, char *argv[])
{
    int rank, size, errs = 0;
    MPI_Datatype vec;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size < 2) {
        fprintf(stderr, "ERROR: this test requires at least 2 ranks\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    MPI_Type_vector(2, 1, 4, MPI_INT, &vec);
    MPI_Type_commit(&vec);

    for (int i = 0; i < 4; ++i) {
        int buf[5] = {0, 0, 0, 0, 0};
        if (0 == rank) {
            buf[0] = 11;
            buf[4] = 22;
            MPI_Send(buf, 1, vec, 1, i, MPI_COMM_WORLD);
        } else if (1 == rank) {
            MPI_Message msg;
            MPI_Request req;
            int flag = 0;

            if (0 == i) {
                MPI_Recv(buf, 1, vec, 0, i, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            } else if (3 == i) {
                while (!flag) {
                    MPI_Improbe(0, i, MPI_COMM_WORLD, &flag, &msg, MPI_STATUS_IGNORE);
                }
            } else {
                MPI_Mprobe(0, i, MPI_COMM_WORLD, &msg, MPI_STATUS_IGNORE);
            }
            if (2 == i) {
                MPI_Imrecv(buf, 1, vec, &msg, &req);
                MPI_Wait(&req, MPI_STATUS_IGNORE);
            } else if (0 != i) {
                MPI_Mrecv(buf, 1, vec, &msg, MPI_STATUS_IGNORE);
            }
            if (11 != buf[0] || 0 != buf[1] || 0 != buf[2] || 0 != buf[3] || 22 != buf[4]) {
                fprintf(stderr, "ERROR: %s got %d %d %d %d %d, expected 11 0 0 0 22\n", names[i],
                        buf[0], buf[1], buf[2], buf[3], buf[4]);
                ++errs;
            }
        }
    }

    MPI_Type_free(&vec);
    if (errs) {
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    /* no rank gets past this if one of them aborts */
    MPI_Barrier(MPI_COMM_WORLD);
    if (0 == rank) {
        printf("matched receive with a datatype: PASSED\n");
    }
    MPI_Finalize();
    return 0;
}
