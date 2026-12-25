/* -*- Mode: C; c-basic-offset:4 ; indent-tabs-mode:nil -*- */
/*
 * Copyright (c) 2026      Dezhen Lu.  All rights reserved.
 * $COPYRIGHT$
 *
 * Additional copyrights may follow
 *
 * $HEADER$
 * SPDX-License-Identifier: BSD-3-Clause-Open-MPI
 *
 * Single-process (no launcher required) test for consecutive
 * MPI_File_iwrite / MPI_File_iread calls on a view whose data has to go
 * through a temporary buffer.  "external32" is such a view on a
 * little-endian host.
 *
 * MPI-5.0 section 14.4.3: the individual file pointer moves by the number of
 * etypes accessed, and it does so when the nonblocking call is made.
 */

#include "ompio_file_info_common.h"

#include <string.h>

#define COUNT  1000
#define ROUNDS 2

int main(int argc, char *argv[])
{
    const char *name = "file_nonblocking_view";
    finfo_result_t res = {0, 0};
    char filename[256];
    static int out[ROUNDS][COUNT], in[ROUNDS][COUNT];
    MPI_Request reqs[ROUNDS];
    MPI_Status stats[ROUNDS];
    MPI_Offset pos, size;
    MPI_File fh;
    int count, rc;

    MPI_Init(&argc, &argv);
    MPI_File_set_errhandler(MPI_FILE_NULL, MPI_ERRORS_RETURN);
    finfo_make_filename(filename, sizeof(filename), "nonblocking");

    for (int r = 0; r < ROUNDS; ++r) {
        for (int i = 0; i < COUNT; ++i) {
            out[r][i] = r * COUNT + i + 1;
        }
    }

    rc = MPI_File_open(MPI_COMM_SELF, filename,
                       MPI_MODE_CREATE | MPI_MODE_RDWR | MPI_MODE_DELETE_ON_CLOSE,
                       MPI_INFO_NULL, &fh);
    finfo_check_rc(&res, rc, "MPI_File_open");
    if (MPI_SUCCESS != rc) {
        MPI_Finalize();
        return finfo_finish(name, &res);
    }
    rc = MPI_File_set_view(fh, 0, MPI_INT, MPI_INT, "external32", MPI_INFO_NULL);
    finfo_check_rc(&res, rc, "MPI_File_set_view(external32)");

    for (int r = 0; r < ROUNDS; ++r) {
        rc = MPI_File_iwrite(fh, out[r], COUNT, MPI_INT, &reqs[r]);
        finfo_check_rc(&res, rc, "MPI_File_iwrite");
        MPI_File_get_position(fh, &pos);
        finfo_check(&res, (r + 1) * COUNT == pos,
                    "MPI_File_iwrite moves the file pointer by the etypes written");
    }
    rc = MPI_Waitall(ROUNDS, reqs, stats);
    finfo_check_rc(&res, rc, "MPI_Waitall(iwrite)");
    for (int r = 0; r < ROUNDS; ++r) {
        MPI_Get_count(&stats[r], MPI_INT, &count);
        finfo_check(&res, COUNT == count, "the iwrite status has the count written");
    }
    MPI_File_get_size(fh, &size);
    finfo_check(&res, (MPI_Offset) (ROUNDS * COUNT * sizeof(int)) == size,
                "the file holds the data written and nothing else");

    MPI_File_seek(fh, 0, MPI_SEEK_SET);
    for (int r = 0; r < ROUNDS; ++r) {
        rc = MPI_File_iread(fh, in[r], COUNT, MPI_INT, &reqs[r]);
        finfo_check_rc(&res, rc, "MPI_File_iread");
        MPI_File_get_position(fh, &pos);
        finfo_check(&res, (r + 1) * COUNT == pos,
                    "MPI_File_iread moves the file pointer by the etypes read");
    }
    rc = MPI_Waitall(ROUNDS, reqs, stats);
    finfo_check_rc(&res, rc, "MPI_Waitall(iread)");
    for (int r = 0; r < ROUNDS; ++r) {
        MPI_Get_count(&stats[r], MPI_INT, &count);
        finfo_check(&res, COUNT == count, "the iread status has the count read");
    }
    finfo_check(&res, 0 == memcmp(in, out, sizeof(out)), "the data round-trips");

    /* Same buffers through the blocking path, at explicit offsets */
    memset(in, 0, sizeof(in));
    rc = MPI_File_read_at(fh, 0, in, ROUNDS * COUNT, MPI_INT, MPI_STATUS_IGNORE);
    finfo_check_rc(&res, rc, "MPI_File_read_at");
    finfo_check(&res, 0 == memcmp(in, out, sizeof(out)),
                "MPI_File_read_at sees what MPI_File_iwrite wrote");

    rc = MPI_File_close(&fh);
    finfo_check_rc(&res, rc, "MPI_File_close");
    MPI_Finalize();
    return finfo_finish(name, &res);
}
