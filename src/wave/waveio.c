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
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "gb/file.h"
#include "gbcli.h"
#include "waveio.h"

int wave_is_float(const gb_file *f)
{
    gb_format fm = gb_format_get(f);

    return fm == GB_NATIVE_FLOAT || fm == GB_XDR_FLOAT || fm == GB_ASCII_FLOAT;
}

int wave_grid_same(const wave_grid *a, const wave_grid *b)
{
    return a->n1 == b->n1 && a->n2 == b->n2 &&
           a->d1 == b->d1 && a->d2 == b->d2 &&
           a->o1 == b->o1 && a->o2 == b->o2;
}

gb_file *wave_model_open(const char *prog, const char *key, const char *path,
                         wave_grid *g)
{
    gb_error e;
    gb_file *f;
    gb_axis  a1, a2;

    gb_error_clear(&e);
    f = gb_open_read(path, &e);
    if (f == NULL) { gbcli_fail(prog, &e); return NULL; }
    a1 = gb_axis_get(f, 1);
    a2 = gb_axis_get(f, 2);
    if (!wave_is_float(f)) {
        fprintf(stderr, "%s: %s= must hold float data; run dd first\n", prog, key);
        goto bad;
    }
    if (gb_ndim(f) < 2 || a1.n < 2 || a2.n < 2 ||
        gb_size(f) != (int64_t)a1.n * a2.n) {
        fprintf(stderr, "%s: %s= must be a 2-d model, depth on axis 1 and x "
                "on axis 2, at least two samples on each\n", prog, key);
        goto bad;
    }
    if (!(a1.d > 0.0) || !(a2.d > 0.0) || !isfinite(a1.d) || !isfinite(a2.d) ||
        !isfinite(a1.o) || !isfinite(a2.o)) {
        fprintf(stderr, "%s: %s= needs d1 and d2 positive and o1, o2 finite, "
                "in metres\n", prog, key);
        goto bad;
    }
    g->n1 = a1.n; g->d1 = a1.d; g->o1 = a1.o;
    g->n2 = a2.n; g->d2 = a2.d; g->o2 = a2.o;
    return f;
bad:
    gb_close(f, &e);
    return NULL;
}

float *wave_model_read(const char *prog, const char *key, gb_file *f,
                       const wave_grid *g)
{
    size_t   n = (size_t)g->n1 * (size_t)g->n2, i;
    float   *m = malloc(n * sizeof *m);
    gb_error e;

    gb_error_clear(&e);
    if (m == NULL) {
        fprintf(stderr, "%s: out of memory\n", prog);
        return NULL;
    }
    if (gb_read_floats(f, m, n, &e) < (ssize_t)n) {
        fprintf(stderr, "%s: %s= ended early\n", prog, key);
        free(m);
        return NULL;
    }
    for (i = 0; i < n; i++) {
        if (!(m[i] > 0.0f) || !isfinite(m[i])) {
            fprintf(stderr, "%s: %s= holds a value that is not positive and "
                    "finite, at sample %lld of axis 1 and %lld of axis 2\n",
                    prog, key, (long long)(i % (size_t)g->n1) + 1,
                    (long long)(i / (size_t)g->n1) + 1);
            free(m);
            return NULL;
        }
    }
    return m;
}

double *wave_xy_read(const char *prog, const char *key, const char *path,
                     int *count)
{
    gb_error e;
    gb_file *f;
    float   *buf = NULL;
    double  *xy  = NULL;
    int      n, i;

    gb_error_clear(&e);
    f = gb_open_read(path, &e);
    if (f == NULL) { gbcli_fail(prog, &e); return NULL; }
    n = gb_ndim(f) >= 2 ? gb_axis_get(f, 2).n : 1;
    if (!wave_is_float(f) || gb_axis_get(f, 1).n != 2 || n < 1 ||
        gb_size(f) != 2 * (int64_t)n) {
        fprintf(stderr, "%s: %s= must be a float table, n1=2 (x then z, in "
                "metres) by n2=points\n", prog, key);
        goto bad;
    }
    buf = malloc((size_t)n * 2 * sizeof *buf);
    xy  = malloc((size_t)n * 2 * sizeof *xy);
    if (buf == NULL || xy == NULL) {
        fprintf(stderr, "%s: out of memory\n", prog);
        goto bad;
    }
    if (gb_read_floats(f, buf, (size_t)n * 2, &e) < 2 * n) {
        fprintf(stderr, "%s: %s= ended early\n", prog, key);
        goto bad;
    }
    for (i = 0; i < 2 * n; i++) {
        xy[i] = buf[i];
        if (!isfinite(xy[i])) {
            fprintf(stderr, "%s: %s= holds a value that is not finite\n",
                    prog, key);
            goto bad;
        }
    }
    *count = n;
    free(buf);
    gb_close(f, &e);
    return xy;
bad:
    free(buf);
    free(xy);
    gb_close(f, &e);
    return NULL;
}
