#ifndef POLYFIT_H
#define POLYFIT_H

/*
 * Least-squares polynomial fit (no external dependencies).
 * Fits polynomial of given degree to (x, y) data of n points.
 * coeffs[0] = highest degree coefficient (like MATLAB polyfit).
 * Returns 0 on success, -1 on failure.
 */
int polyfit(const float *x, const float *y, int n, int degree,
            float *coeffs);

/* Evaluate polynomial using Horner's method.
 * coeffs[0] = highest degree, coeffs[degree] = constant term. */
float polyval(const float *coeffs, int degree, float x);

#endif /* POLYFIT_H */
