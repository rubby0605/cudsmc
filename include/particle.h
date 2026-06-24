#ifndef PARTICLE_H
#define PARTICLE_H

#include "types.h"

/* Initialize particle at surface with random position */
void particle_init_surface(Particle *p, float Radii);

/* Update grid indices from current position */
void particle_update_indices(Particle *p, float Radii, int ftd, int ffd,
                             float unih, float alpha2, int use_exp_grid);

#endif /* PARTICLE_H */
