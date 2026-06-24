/*
 * CUDA MC shadow/flux computation for planetary ray tracing.
 *
 * Replaces Embree (CPU-only) with GPU brute-force ray-triangle intersection.
 * Each CUDA thread handles one (face, timestep) pair and runs Nmonte MC samples.
 *
 * For typical planetary meshes (1k-100k faces), brute-force O(N) per ray is
 * acceptable on GPU due to massive parallelism. For very large meshes,
 * a linear BVH could be added later.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* CUDA headers */
#include <cuda_runtime.h>
#include <curand_kernel.h>

/* ── Host-side includes (C linkage) ── */
extern "C" {
#include "raytracer.h"
#include "constants.h"
#include "fileio.h"
}

/* ── Error checking macro ── */
#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

/* ── Device-side Vec3 helpers ── */

typedef struct { float x, y, z; } DVec3;

__device__ static inline float dvec3_dot(DVec3 a, DVec3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ static inline DVec3 dvec3_sub(DVec3 a, DVec3 b) {
    return DVec3{a.x - b.x, a.y - b.y, a.z - b.z};
}

__device__ static inline DVec3 dvec3_cross(DVec3 a, DVec3 b) {
    return DVec3{
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

__device__ static inline float dvec3_len(DVec3 v) {
    return sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
}

__device__ static inline DVec3 dvec3_scale(DVec3 v, float s) {
    return DVec3{v.x * s, v.y * s, v.z * s};
}

__device__ static inline DVec3 dvec3_normalize(DVec3 v) {
    float l = dvec3_len(v);
    if (l < 1e-30f) return DVec3{0, 0, 0};
    return dvec3_scale(v, 1.0f / l);
}

__device__ static inline DVec3 dvec3_add(DVec3 a, DVec3 b) {
    return DVec3{a.x + b.x, a.y + b.y, a.z + b.z};
}

/* ── Möller–Trumbore ray-triangle intersection ── */

__device__ static int ray_triangle_intersect(
    DVec3 orig, DVec3 dir,
    DVec3 v0, DVec3 v1, DVec3 v2,
    float *t_out)
{
    const float EPSILON = 1e-7f;

    DVec3 e1 = dvec3_sub(v1, v0);
    DVec3 e2 = dvec3_sub(v2, v0);
    DVec3 h = dvec3_cross(dir, e2);
    float a = dvec3_dot(e1, h);

    if (a > -EPSILON && a < EPSILON) return 0;  /* parallel */

    float f = 1.0f / a;
    DVec3 s = dvec3_sub(orig, v0);
    float u = f * dvec3_dot(s, h);
    if (u < 0.0f || u > 1.0f) return 0;

    DVec3 q = dvec3_cross(s, e1);
    float v = f * dvec3_dot(dir, q);
    if (v < 0.0f || u + v > 1.0f) return 0;

    float t = f * dvec3_dot(e2, q);
    if (t > EPSILON) {
        *t_out = t;
        return 1;
    }
    return 0;
}

/* ── Device: check if ray is occluded by any face ── */

__device__ static int ray_occluded(
    DVec3 origin, DVec3 dir,
    const float *d_spot, const int *d_facet,
    int nface, int skip_face)
{
    for (int i = 0; i < nface; i++) {
        if (i == skip_face) continue;

        int i0 = d_facet[i * 3 + 0];
        int i1 = d_facet[i * 3 + 1];
        int i2 = d_facet[i * 3 + 2];

        DVec3 v0 = {d_spot[i0 * 3 + 0], d_spot[i0 * 3 + 1], d_spot[i0 * 3 + 2]};
        DVec3 v1 = {d_spot[i1 * 3 + 0], d_spot[i1 * 3 + 1], d_spot[i1 * 3 + 2]};
        DVec3 v2 = {d_spot[i2 * 3 + 0], d_spot[i2 * 3 + 1], d_spot[i2 * 3 + 2]};

        float t;
        if (ray_triangle_intersect(origin, dir, v0, v1, v2, &t)) {
            return 1;  /* occluded */
        }
    }
    return 0;
}

/* ── Device: random point on triangle (barycentric) ── */

__device__ static DVec3 random_point_on_tri(
    DVec3 a, DVec3 b, DVec3 c, curandState *state)
{
    float r1 = sqrtf(curand_uniform(state));
    float r2 = curand_uniform(state);

    /* P = (1-r1)*A + r1*(1-r2)*B + r1*r2*C */
    float w0 = 1.0f - r1;
    float w1 = r1 * (1.0f - r2);
    float w2 = r1 * r2;

    return DVec3{
        w0 * a.x + w1 * b.x + w2 * c.x,
        w0 * a.y + w1 * b.y + w2 * c.y,
        w0 * a.z + w1 * b.z + w2 * c.z
    };
}

/* ══════════════════════════════════════════════════════════════════════
 * CUDA Kernels
 * ══════════════════════════════════════════════════════════════════════ */

/* Kernel: compute face normals, areas, centroids */
__global__ void kernel_compute_normals(
    const float *d_spot, const int *d_facet,
    float *d_normal, float *d_area, float *d_centroid, float *d_dir,
    int nface)
{
    int nf = blockIdx.x * blockDim.x + threadIdx.x;
    if (nf >= nface) return;

    int i0 = d_facet[nf * 3 + 0];
    int i1 = d_facet[nf * 3 + 1];
    int i2 = d_facet[nf * 3 + 2];

    DVec3 aa = {d_spot[i0 * 3], d_spot[i0 * 3 + 1], d_spot[i0 * 3 + 2]};
    DVec3 bb = {d_spot[i1 * 3], d_spot[i1 * 3 + 1], d_spot[i1 * 3 + 2]};
    DVec3 cc = {d_spot[i2 * 3], d_spot[i2 * 3 + 1], d_spot[i2 * 3 + 2]};

    /* Centroid */
    d_centroid[nf * 3 + 0] = (aa.x + bb.x + cc.x) / 3.0f;
    d_centroid[nf * 3 + 1] = (aa.y + bb.y + cc.y) / 3.0f;
    d_centroid[nf * 3 + 2] = (aa.z + bb.z + cc.z) / 3.0f;

    /* Cross product for normal and area */
    DVec3 c1 = dvec3_sub(bb, aa);
    DVec3 c2 = dvec3_sub(cc, aa);
    DVec3 cross = dvec3_cross(c1, c2);
    float area = dvec3_len(cross) / 2.0f;
    d_area[nf] = area;

    /* Normalize */
    DVec3 normal = dvec3_normalize(dvec3_cross(
        dvec3_normalize(c2), dvec3_normalize(c1)));

    /* Ensure outward-facing (dot with centroid > 0) */
    DVec3 cent = {d_centroid[nf * 3], d_centroid[nf * 3 + 1], d_centroid[nf * 3 + 2]};
    if (dvec3_dot(normal, cent) < 0) {
        normal = dvec3_scale(normal, -1.0f);
    }

    d_normal[nf * 3 + 0] = normal.x;
    d_normal[nf * 3 + 1] = normal.y;
    d_normal[nf * 3 + 2] = normal.z;

    /* Direction (theta, phi) */
    d_dir[nf * 2 + 0] = asinf(normal.z);
    float fi = atan2f(normal.x, normal.y);
    if (fi < 0) fi += 2.0f * 3.14159265f;
    d_dir[nf * 2 + 1] = fi;
}

/* Kernel: MC flux computation (one thread per face*timestep) */
__global__ void kernel_flux_compute(
    const float *d_spot, const int *d_facet,
    const float *d_normal, float *d_F,
    int nface, int tt, int Nmonte, float za)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = nface * tt;
    if (idx >= total) return;

    int nf = idx / tt;
    int t = idx % tt;

    /* Solar direction for this timestep */
    float fi = ((t + 0.5f) / tt) * 2.0f * 3.14159265f + 3.14159265f;
    DVec3 solar = {cosf(-za) * sinf(fi), cosf(-za) * cosf(fi), sinf(-za)};

    /* Face normal */
    DVec3 fn = {d_normal[nf * 3], d_normal[nf * 3 + 1], d_normal[nf * 3 + 2]};

    /* Base flux = dot(solar, normal) */
    float c6 = dvec3_dot(solar, fn);
    if (c6 < 0.0f) {
        d_F[nf * tt + t] = 0.0f;
        return;
    }

    /* Triangle vertices for this face */
    int i0 = d_facet[nf * 3 + 0];
    int i1 = d_facet[nf * 3 + 1];
    int i2 = d_facet[nf * 3 + 2];
    DVec3 aa = {d_spot[i0 * 3], d_spot[i0 * 3 + 1], d_spot[i0 * 3 + 2]};
    DVec3 bb = {d_spot[i1 * 3], d_spot[i1 * 3 + 1], d_spot[i1 * 3 + 2]};
    DVec3 cc = {d_spot[i2 * 3], d_spot[i2 * 3 + 1], d_spot[i2 * 3 + 2]};

    /* Initialize per-thread RNG */
    curandState rng;
    curand_init((unsigned long long)idx + 42, 0, 0, &rng);

    /* MC shadow sampling */
    int shadow_count = 0;
    float eps = 1e-3f;

    for (int mc = 0; mc < Nmonte; mc++) {
        DVec3 pot = random_point_on_tri(aa, bb, cc, &rng);

        /* Offset origin along face normal to avoid self-hit */
        DVec3 origin = {
            pot.x + eps * fn.x,
            pot.y + eps * fn.y,
            pot.z + eps * fn.z
        };

        if (ray_occluded(origin, solar, d_spot, d_facet, nface, nf)) {
            shadow_count++;
        }
    }

    d_F[nf * tt + t] = (1.0f - (float)shadow_count / Nmonte) * c6;
}

/* ══════════════════════════════════════════════════════════════════════
 * Host-side functions (C linkage for main.c)
 * ══════════════════════════════════════════════════════════════════════ */

extern "C" {

Mesh *mesh_load(const char *vertex_file, const char *face_file,
                int npoint, int nface) {
    Mesh *m = (Mesh *)calloc(1, sizeof(Mesh));
    m->npoint = npoint;
    m->nface = nface;
    m->spot = (float (*)[3])calloc(npoint, sizeof(float[3]));
    m->facet = (int (*)[3])calloc(nface, sizeof(int[3]));
    m->face_normal = (float (*)[3])calloc(nface, sizeof(float[3]));
    m->face_area = (float *)calloc(nface, sizeof(float));
    m->loc_xyz = (float (*)[3])calloc(nface, sizeof(float[3]));
    m->dir = (float (*)[2])calloc(nface, sizeof(float[2]));

    FILE *fp = fopen(vertex_file, "r");
    if (!fp) { fprintf(stderr, "Cannot open %s\n", vertex_file); return m; }
    for (int i = 0; i < npoint; i++) {
        fscanf(fp, "%f %f %f", &m->spot[i][0], &m->spot[i][1],
               &m->spot[i][2]);
    }
    fclose(fp);

    fp = fopen(face_file, "r");
    if (!fp) { fprintf(stderr, "Cannot open %s\n", face_file); return m; }
    for (int i = 0; i < nface; i++) {
        fscanf(fp, "%d %d %d", &m->facet[i][0], &m->facet[i][1],
               &m->facet[i][2]);
        m->facet[i][0]--;  /* 1-based to 0-based */
        m->facet[i][1]--;
        m->facet[i][2]--;
    }
    fclose(fp);

    return m;
}

void mesh_free(Mesh *m) {
    if (!m) return;
    free(m->spot);
    free(m->facet);
    free(m->face_normal);
    free(m->face_area);
    free(m->loc_xyz);
    free(m->dir);
    free(m);
}

void mesh_compute_normals(Mesh *m) {
    /* Upload mesh to GPU, compute normals there, download results */
    int npoint = m->npoint;
    int nface = m->nface;

    /* Flatten arrays for GPU */
    float *h_spot = (float *)m->spot;    /* already [npoint][3] = flat float* */
    int *h_facet = (int *)m->facet;      /* already [nface][3] = flat int* */

    /* Allocate device memory */
    float *d_spot, *d_normal, *d_area, *d_centroid, *d_dir;
    int *d_facet;

    CUDA_CHECK(cudaMalloc(&d_spot, npoint * 3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_facet, nface * 3 * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_normal, nface * 3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_area, nface * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_centroid, nface * 3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dir, nface * 2 * sizeof(float)));

    /* Upload */
    CUDA_CHECK(cudaMemcpy(d_spot, h_spot, npoint * 3 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_facet, h_facet, nface * 3 * sizeof(int), cudaMemcpyHostToDevice));

    /* Launch kernel */
    int threads = 256;
    int blocks = (nface + threads - 1) / threads;
    kernel_compute_normals<<<blocks, threads>>>(
        d_spot, d_facet, d_normal, d_area, d_centroid, d_dir, nface);
    CUDA_CHECK(cudaDeviceSynchronize());

    /* Download results */
    CUDA_CHECK(cudaMemcpy(m->face_normal, d_normal, nface * 3 * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(m->face_area, d_area, nface * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(m->loc_xyz, d_centroid, nface * 3 * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(m->dir, d_dir, nface * 2 * sizeof(float), cudaMemcpyDeviceToHost));

    /* Cleanup */
    cudaFree(d_spot);
    cudaFree(d_facet);
    cudaFree(d_normal);
    cudaFree(d_area);
    cudaFree(d_centroid);
    cudaFree(d_dir);
}

Vec3 random_point_on_triangle(Vec3 a, Vec3 b, Vec3 c, unsigned int *seed) {
    float r1 = sqrtf((float)rand_r(seed) / RAND_MAX);
    float r2 = (float)rand_r(seed) / RAND_MAX;
    Vec3 result;
    result.x = (1.0f - r1) * a.x + r1 * (1.0f - r2) * b.x + r1 * r2 * c.x;
    result.y = (1.0f - r1) * a.y + r1 * (1.0f - r2) * b.y + r1 * r2 * c.y;
    result.z = (1.0f - r1) * a.z + r1 * (1.0f - r2) * b.z + r1 * r2 * c.z;
    return result;
}

void run_raytracer(const char *mesh_vertex_file, const char *mesh_face_file,
                   int npoint, int nface, float za_deg, int tt, int Nmonte,
                   const char *output_file, int nthreads) {
    (void)nthreads;  /* not used — GPU handles parallelism */

    printf("Loading mesh: %d vertices, %d faces\n", npoint, nface);
    Mesh *m = mesh_load(mesh_vertex_file, mesh_face_file, npoint, nface);
    mesh_compute_normals(m);

    float za = za_deg / 180.0f * 3.14159265f;

    /* Flatten host arrays */
    float *h_spot = (float *)m->spot;
    int *h_facet = (int *)m->facet;
    float *h_normal = (float *)m->face_normal;

    /* Allocate device memory */
    float *d_spot, *d_normal, *d_F;
    int *d_facet;

    CUDA_CHECK(cudaMalloc(&d_spot, npoint * 3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_facet, nface * 3 * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_normal, nface * 3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_F, (size_t)nface * tt * sizeof(float)));

    /* Upload mesh data to GPU */
    CUDA_CHECK(cudaMemcpy(d_spot, h_spot, npoint * 3 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_facet, h_facet, nface * 3 * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_normal, h_normal, nface * 3 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_F, 0, (size_t)nface * tt * sizeof(float)));

    /* Launch flux kernel */
    int total_work = nface * tt;
    int threads = 128;
    int blocks = (total_work + threads - 1) / threads;

    printf("Launching CUDA flux kernel: %d blocks x %d threads (%d work items)\n",
           blocks, threads, total_work);
    printf("  MC samples per face: %d\n", Nmonte);

    kernel_flux_compute<<<blocks, threads>>>(
        d_spot, d_facet, d_normal, d_F,
        nface, tt, Nmonte, za);
    CUDA_CHECK(cudaDeviceSynchronize());

    printf("GPU computation complete.\n");

    /* Download results */
    float *F = (float *)calloc((size_t)nface * tt, sizeof(float));
    CUDA_CHECK(cudaMemcpy(F, d_F, (size_t)nface * tt * sizeof(float), cudaMemcpyDeviceToHost));

    /* Write output */
    write_flux_dat(output_file, F, nface, tt);
    printf("Flux written to %s\n", output_file);

    /* Cleanup */
    cudaFree(d_spot);
    cudaFree(d_facet);
    cudaFree(d_normal);
    cudaFree(d_F);
    free(F);
    mesh_free(m);
}

} /* extern "C" */
