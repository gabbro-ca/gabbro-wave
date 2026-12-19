/* reading the models and coordinate tables every engine here takes.
 *
 * Written by Aaron Girard, Center for Wave Phenomena,
 * Colorado School of Mines, December 2026.
 *
 * Copyright 2026 The gabbro authors
 *
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: 2026 The gabbro authors
 * Provenance: original work.
 */
#ifndef GB_WAVEIO_H
#define GB_WAVEIO_H

#include "gb/file.h"

#ifdef __cplusplus
extern "C" {
#endif

/* the sampling of a 2-d model: depth on axis 1, x on axis 2 */
typedef struct {
    int    n1, n2;
    double d1, d2;      /* [m] */
    double o1, o2;      /* [m] */
} wave_grid;

/* 1 when f holds float32 samples */
int wave_is_float(const gb_file *f);

/* 1 when the two grids have the same shape and sampling */
int wave_grid_same(const wave_grid *a, const wave_grid *b);

/* open a 2-d float model named by the parameter key and read its
 * grid; the samples are read later by wave_model_read. on a refusal
 * the message is printed in prog's name and NULL returned */
gb_file *wave_model_open(const char *prog, const char *key, const char *path,
                         wave_grid *g);

/* the samples of an opened model, n2 by n1, each held to positive
 * and finite; closes nothing. returns NULL, the message printed, on
 * a short file, a bad value or no memory */
float *wave_model_read(const char *prog, const char *key, gb_file *f,
                       const wave_grid *g);

/* a coordinate table named by the parameter key: float, n1 = 2 (x
 * then z, metres), n2 = points, into doubles [n2][2]; *count the
 * points. returns NULL, the message printed, on any refusal */
double *wave_xy_read(const char *prog, const char *key, const char *path,
                     int *count);

#ifdef __cplusplus
}
#endif

#endif /* GB_WAVEIO_H */
