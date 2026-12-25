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
 * Single-process (no launcher required) test that an open file carries
 * OMPI_FILE_ASSERT_NO_ACCEL_BUF only if the application asserted that it
 * uses no accelerator memory.  With the flag set, OMPIO does not check
 * whether a buffer is device memory and passes the device pointer to
 * pwrite() / pread().  Looking at the flag needs no accelerator.
 */

#include "ompi_config.h"

#include "ompi/file/file.h"
#include "ompio_file_info_common.h"

int main(int argc, char *argv[])
{
    const char *name = "file_accel_assert";
    finfo_result_t res = {0, 0};
    char filename[256];
    char kinds[MPI_MAX_INFO_VAL + 1];
    MPI_Info info;
    MPI_File fh;
    int rc;

    unsetenv("OMPI_MCA_mpi_memory_alloc_kinds");

    MPI_Init(&argc, &argv);
    MPI_File_set_errhandler(MPI_FILE_NULL, MPI_ERRORS_RETURN);

    MPI_Comm_get_info(MPI_COMM_WORLD, &info);
    rc = finfo_info_get(info, "mpi_memory_alloc_kinds", kinds);
    MPI_Info_free(&info);
    if (rc) {
        printf("SKIP: mpi_memory_alloc_kinds is set to '%s'\n", kinds);
        MPI_Finalize();
        return 77;
    }

    finfo_make_filename(filename, sizeof(filename), "accel-assert");
    rc = MPI_File_open(MPI_COMM_SELF, filename,
                       MPI_MODE_CREATE | MPI_MODE_RDWR | MPI_MODE_DELETE_ON_CLOSE,
                       MPI_INFO_NULL, &fh);
    finfo_check_rc(&res, rc, "MPI_File_open");
    if (MPI_SUCCESS == rc) {
        finfo_check(&res, 0 == (fh->f_flags & OMPI_FILE_ASSERT_NO_ACCEL_BUF),
                    "no assertion about accelerator memory without the info key");
        rc = MPI_File_close(&fh);
        finfo_check_rc(&res, rc, "MPI_File_close");
    }

    MPI_Finalize();
    return finfo_finish(name, &res);
}
