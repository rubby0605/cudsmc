#ifndef COLLISION_H
#define COLLISION_H

#include "types.h"

/* Check if collision should occur (accumulative probability) */
int collision_check(float *real_col_p, float col_threshold,
                    float ds, float local_density, float cross_section);

/* Execute elastic hard-sphere collision in CM frame.
 * v = test particle velocity (modified in place)
 * v2 = collision partner velocity */
void collision_execute(Vec3 *v, Vec3 v2);

/* Sample collision partner speed from polynomial CDF using bisection */
float collision_sample_speed(const PolyFit *pf, float rand_val, int nn);

#endif /* COLLISION_H */
