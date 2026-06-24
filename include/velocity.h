#ifndef VELOCITY_H
#define VELOCITY_H

#include "types.h"

/* Build MB velocity lookup table (23 temps from 20K to 240K) */
void velocity_table_init(VelocityTable *vt, float mmass, float mole,
                         float k_B);

/* Sample a speed from the table for given temperature */
float velocity_sample(const VelocityTable *vt, float T_local,
                       unsigned int *seed);

/* Compute outgoing speed with sticking coefficient */
float velocity_sticking(float vr, float v_old_sq, float alpha);

#endif /* VELOCITY_H */
