#ifndef DOTATTENTION_H
#define DOTATTENTION_H
#include <stddef.h>

typedef struct { size_t rows, cols, count; double *data; } da_matrix;
typedef struct {
    size_t heads;
    int causal;
    size_t past;
    const unsigned char *mask; /* row-major, 1 permits a key */
    size_t mask_count;
} da_options;

typedef enum { DA_OK, DA_INVALID, DA_ALLOC } da_status;

/* Non-overlapping outputs. No output is changed on error. */
da_status da_forward(da_matrix q, da_matrix k, da_matrix v,
                     da_options options, da_matrix y);
da_status da_backward(da_matrix q, da_matrix k, da_matrix v,
                      da_options options, da_matrix dy,
                      da_matrix dq, da_matrix dk, da_matrix dv);
#endif
