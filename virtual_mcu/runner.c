#include "kernel.h"
#include "fixtures.h"

#define COUNT (sizeof(inputs) / sizeof(inputs[0]))
static float results[COUNT][2];

// Linux ARM EABI for QEMU user mode only. No system calls in kernel.c.
extern int emit(int fd, const void *data, unsigned bytes);
int run(void) {
    for (unsigned i = 0; i < COUNT; ++i)
        for (unsigned j = 0; j < 2; ++j)
            results[i][j] = predict(&models[j], inputs[i]);
    return emit(1, results, sizeof(results)) != (int)sizeof(results);
}

__asm__(".syntax unified\n.thumb\n"
        ".global _start\n.thumb_func\n_start:\n"
        "bl run\n"
        "movs r7, #1\n"
        "svc #0\n"
        ".thumb_func\nemit:\n"
        "push {r7, lr}\n"
        "movs r7, #4\n"
        "svc #0\n"
        "pop {r7, pc}\n");
