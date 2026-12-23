/* Substep loop of BodyEnv.step. Mirrors env.py term for term;
 * tests/test_fastcore.py holds the two together.
 *
 * Bodies are copied into blocks of W lanes, so every `LANES` loop below does
 * the same arithmetic on W bodies and compiles to vector instructions.
 * Segment order: torso, left thigh, left shin, right thigh, right shin. */
#include <math.h>

#define W 16
#define LANES for (int i = 0; i < W; i++)
#define HALF_PI 1.57079632679489661923f

typedef struct {
    float dt, joint_k, joint_c, limit_k, ground_y, ground_k, ground_c;
    float damping, max_speed, max_omega, joint_friction, no_load_speed;
} Params;

typedef float Lane[W];

static const int PARENT[4] = {0, 1, 0, 3}, CHILD[4] = {1, 2, 3, 4};
static const float SIDE[4] = {-1, 1, 1, 1};

static inline float clampf(float x, float cap) {
    return x < -cap ? -cap : x > cap ? cap : x;
}

/* Branch-free sine and cosine, within 2e-6 over +/-60 rad. */
static inline void sincos_poly(float a, float *sine, float *cosine) {
    float q = floorf(a * (1 / HALF_PI) + .5f);
    float r = (a - q * 1.5707962513f) - q * 7.5497894e-8f, z = r * r;
    float s = r + r * z * (-1.6666654611e-1f + z * (8.3321608736e-3f - z * 1.9515295891e-4f));
    float c = 1 - .5f * z + z * z * (4.166664568298827e-2f
              + z * (-1.388731625493765e-3f + z * 2.443315711809948e-5f));
    int k = (int)q & 3;
    float u = k & 1 ? c : s, w = k & 1 ? s : c;
    *sine = k & 2 ? -u : u;
    *cosine = (k == 1) | (k == 2) ? -w : w;
}

static inline float unit_range(float x) {
    return x < 0 ? 0 : x > 1 ? 1 : x;
}

static void step_block(int substeps, const Params *p, Lane x[5], Lane y[5], Lane vx[5],
                       Lane vy[5], Lane th[5], Lane om[5], Lane h[5], Lane m[5], Lane in[5],
                       Lane g, Lane mu, Lane tq[4], Lane cap[4], Lane hip, Lane klo, Lane khi,
                       Lane slope, Lane bump, Lane wave, Lane edge, Lane contact[2]) {
    /* Zero turns the torque-speed limit off: the line is then flat. */
    float per_speed = p->no_load_speed > 0 ? 1 / p->no_load_speed : 0;
    for (int n = 0; n < substeps; n++) {
        Lane fx[5], fy[5], mz[5], ox[5], oy[5];
        for (int s = 0; s < 5; s++) LANES {
            float sine, cosine;
            sincos_poly(th[s][i], &sine, &cosine);
            ox[s][i] = h[s][i] * cosine;
            oy[s][i] = h[s][i] * sine;
            fx[s][i] = -p->damping * m[s][i] * vx[s][i] / p->dt;
            fy[s][i] = -m[s][i] * g[i] - p->damping * m[s][i] * vy[s][i] / p->dt;
            mz[s][i] = -p->damping * in[s][i] * om[s][i] / p->dt;
        }
        for (int j = 0; j < 4; j++) {
            int a = PARENT[j], c = CHILD[j], knee = j % 2;
            LANES {
                float ax = SIDE[j] * ox[a][i], ay = SIDE[j] * oy[a][i];
                float cx = -ox[c][i], cy = -oy[c][i];
                float dx = x[c][i] + cx - x[a][i] - ax, dy = y[c][i] + cy - y[a][i] - ay;
                float dvx = vx[c][i] - cy * om[c][i] - vx[a][i] + ay * om[a][i];
                float dvy = vy[c][i] + cx * om[c][i] - vy[a][i] - ax * om[a][i];
                float px = -p->joint_k * dx - p->joint_c * dvx;
                float py = -p->joint_k * dy - p->joint_c * dvy;
                float rel = th[c][i] - th[a][i];
                float lo = knee ? klo[i] : -HALF_PI - hip[i];
                float hi = knee ? khi[i] : -HALF_PI + hip[i];
                float over = rel > hi ? rel - hi : 0, under = lo > rel ? lo - rel : 0;
                float rate = om[c][i] - om[a][i], share = rate * per_speed;
                float most = cap[j][i] * unit_range(1 - share);
                float least = -cap[j][i] * unit_range(1 + share);
                float motor = tq[j][i] < least ? least : tq[j][i] > most ? most : tq[j][i];
                float t = motor - p->limit_k * (over - under) - p->joint_friction * rate;
                fx[c][i] += px; fy[c][i] += py; mz[c][i] += cx * py - cy * px + t;
                fx[a][i] -= px; fy[a][i] -= py; mz[a][i] -= ax * py - ay * px + t;
            }
        }
        for (int side = 0; side < 2; side++) {
            int s = 2 + 2 * side;
            LANES {
                float ahead = x[s][i] + ox[s][i] - edge[i], sine, cosine;
                float along = ahead > 0 ? ahead : 0;
                sincos_poly(wave[i] * along, &sine, &cosine);
                float ground = p->ground_y + slope[i] * along + bump[i] * (1 - cosine) / 2;
                float grade = ahead > 0 ? slope[i] + bump[i] * wave[i] * sine / 2 : 0;
                float ny = 1 / sqrtf(1 + grade * grade), nx = -grade * ny;
                float pen = (ground - y[s][i] - oy[s][i]) * ny;
                float foot_vx = vx[s][i] - oy[s][i] * om[s][i];
                float foot_vy = vy[s][i] + ox[s][i] * om[s][i];
                float slip = foot_vx * ny - foot_vy * nx;
                float sink = foot_vx * nx + foot_vy * ny;
                float push = p->ground_k * pen - p->ground_c * sink;
                float normal = (pen > 0) & (push > 0) ? push : 0;
                float grip = 1 - 2 / (1 + expf(6 * clampf(slip, 5)));   /* tanh(3 slip) */
                float drag = -grip * mu[i] * normal;
                contact[side][i] = pen > 0;
                float px = drag * ny + normal * nx, py = normal * ny - drag * nx;
                fx[s][i] += px; fy[s][i] += py;
                mz[s][i] += ox[s][i] * py - oy[s][i] * px;
            }
        }
        for (int s = 0; s < 5; s++) LANES {
            vx[s][i] = clampf(vx[s][i] + fx[s][i] / m[s][i] * p->dt, p->max_speed);
            vy[s][i] = clampf(vy[s][i] + fy[s][i] / m[s][i] * p->dt, p->max_speed);
            om[s][i] = clampf(om[s][i] + mz[s][i] / in[s][i] * p->dt, p->max_omega);
            x[s][i] += vx[s][i] * p->dt;
            y[s][i] += vy[s][i] * p->dt;
            th[s][i] += om[s][i] * p->dt;
        }
    }
}

void proteus_substeps(int bodies, int substeps, const Params *p,
                      float *pos, float *vel, float *theta, float *omega,
                      const float *half, const float *mass, const float *inertia,
                      const float *gravity, const float *friction, const float *torque,
                      const float *caps,
                      const float *hip_limit, const float *knee_lo, const float *knee_hi,
                      const float *slopes, const float *bumps, const float *waves,
                      const float *edges,
                      float *contact_left, float *contact_right) {
    for (int start = 0; start < bodies; start += W) {
        Lane x[5], y[5], vx[5], vy[5], th[5], om[5], h[5], m[5], in[5];
        Lane g, mu, tq[4], cap[4], hip, klo, khi, slope, bump, wave, edge, contact[2];
        LANES {
            int b = start + i < bodies ? start + i : bodies - 1;   /* pad the last block */
            for (int s = 0; s < 5; s++) {
                x[s][i] = pos[10*b + 2*s];  y[s][i] = pos[10*b + 2*s + 1];
                vx[s][i] = vel[10*b + 2*s]; vy[s][i] = vel[10*b + 2*s + 1];
                th[s][i] = theta[5*b + s];  om[s][i] = omega[5*b + s];
                h[s][i] = half[5*b + s];    m[s][i] = mass[5*b + s];
                in[s][i] = inertia[5*b + s];
            }
            for (int j = 0; j < 4; j++) {
                tq[j][i] = torque[4*b + j]; cap[j][i] = caps[4*b + j];
            }
            g[i] = gravity[b]; mu[i] = friction[b];
            hip[i] = hip_limit[b]; klo[i] = knee_lo[b]; khi[i] = knee_hi[b];
            slope[i] = slopes[b]; bump[i] = bumps[b]; wave[i] = waves[b]; edge[i] = edges[b];
        }
        step_block(substeps, p, x, y, vx, vy, th, om, h, m, in, g, mu, tq, cap, hip, klo, khi,
                   slope, bump, wave, edge, contact);
        for (int i = 0; i < W && start + i < bodies; i++) {
            int b = start + i;
            for (int s = 0; s < 5; s++) {
                pos[10*b + 2*s] = x[s][i];  pos[10*b + 2*s + 1] = y[s][i];
                vel[10*b + 2*s] = vx[s][i]; vel[10*b + 2*s + 1] = vy[s][i];
                theta[5*b + s] = th[s][i];  omega[5*b + s] = om[s][i];
            }
            contact_left[b] = contact[0][i]; contact_right[b] = contact[1][i];
        }
    }
}
