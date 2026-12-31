/* Optional FP64 contractions. No Python ABI, compiler at run time,
 * fast-math, allocator, linked thread runtime or writable global state. */
#include <stdatomic.h>
#include <stdint.h>

#if (defined(MOSAIC_TARGET_AARCH64) && !defined(__aarch64__)) || \
    (defined(MOSAIC_TARGET_X86_64) && !defined(__x86_64__))
#error "C compiler target does not match the MOSAIC wheel architecture"
#endif

typedef int64_t I;
enum { C = 128, MAX_IN = 4, MAX_OUT = 64, MAX_PATHS = 32 };

int mosaic_cpu_abi(void) {
    return 2;
}

/* Borrow the caller's GNU OpenMP team via its synchronous GOMP_parallel
 * entry point. Each task owns whole outputs and keeps their summation order.
 * Dynamic teams may supply fewer workers than requested, even just one. */
typedef struct {
    void (*parallel)(void (*)(void *), void *, unsigned, unsigned);
    int threads, used;
} Team;

typedef int (*Range)(const void *, I, I);
enum { MAX_TASKS = 64 };
typedef struct {
    const void *args;
    Range run;
    I n, tasks;
    atomic_int next, used;
    int status[MAX_TASKS];
} Work;

static void worker(void *arg) {
    Work *w = arg;
    atomic_fetch_add_explicit(&w->used, 1, memory_order_relaxed);
    for (;;) {
        int i = atomic_fetch_add_explicit(&w->next, 1, memory_order_relaxed);
        if (i >= w->tasks)
            break;
        w->status[i] = w->run(w->args, w->n*i/w->tasks, w->n*(i+1)/w->tasks);
    }
}

static int dispatch(Team *team, I n, Range run, const void *args) {
    if (!team)
        return run(args, 0, n);
    if (!team->parallel || team->threads < 1 || team->threads > MAX_TASKS)
        return -1;
    int threads = team->threads < n ? team->threads : (int)n;
    Work w = {.args=args, .run=run, .n=n, .tasks=threads};
    team->parallel(worker, &w, (unsigned)threads, 0);
    team->used = atomic_load_explicit(&w.used, memory_order_relaxed);
    for (int i = 0; i < threads; ++i)
        if (w.status[i])
            return w.status[i];
    return 0;
}

static int finite_values(const double *x, I n) {
    int invalid = 0;
    for (I i = 0; i < n; ++i)
        invalid |= !__builtin_isfinite(x[i]);
    return !invalid;
}

/* Contiguous magnetic blocks in the e3nn [multiplicity, component] layout.
 * Each path has one input block and its own distinct output block. */
static int layout(const I *paths, I P, I U, I V, I *begin, I *end) {
    if (U < 1 || U > MAX_IN || V < 1 || V > MAX_OUT || P < 1 || P > MAX_PATHS)
        return 0;
    for (I u = 0; u < U; ++u)
        end[u] = 0;
    I next = 0;
    for (I p = 0; p < P; ++p) {
        const I *s = paths + 4 * p;
        if (s[0] < 0 || s[0] >= s[1] || s[1] > U || s[2] != next ||
            s[2] >= s[3] || s[3] > V || s[3] - s[2] > 9)
            return 0;
        for (I u = s[0]; u < s[1]; ++u) {
            if (end[u] && (begin[u] != s[0] || end[u] != s[1]))
                return 0;
            begin[u] = s[0];
            end[u] = s[1];
        }
        next = s[3];
    }
    for (I u = 0; u < U; ++u)
        if (!end[u])
            return 0;
    return next == V;
}

typedef struct {
    const double *x, *g, *w, *dw, *coeff;
    const I *paths;
    double *J, *B, *L;
    I U, V, P;
} Split;

/* Model-normalized angular coefficients are [edge, value/dx/dy/dz, U, V].
 * Accumulate g*T(dX,...) and g*T(X,A',W') while writing J. */
static int split_edges(const void *args, I start, I stop) {
    const Split *job = args;
    const I E = stop-start, U = job->U, V = job->V, P = job->P, *paths = job->paths;
    I begin[MAX_IN], end[MAX_IN];
    if (!layout(paths, P, U, V, begin, end))
        return 1;
    const double *x = job->x + start*U*C, *g = job->g + start*V*C;
    const double *w = job->w + start*P*C, *dw = job->dw + start*3*P*C;
    const double *coeff = job->coeff + start*4*U*V;
    double *restrict J = job->J + start*3*V*C, *restrict L = job->L + start*9;
    double *restrict B = job->B ? job->B + start*3*U*C : 0;
    if (!finite_values(x, E*U*C) || !finite_values(g, E*V*C) ||
        !finite_values(w, E*P*C) || !finite_values(dw, E*3*P*C) ||
        !finite_values(coeff, E*4*U*V))
        return 2;
    for (I e = 0; e < E; ++e) {
        double sender[MAX_IN][C], mixed[3][MAX_IN][C];
        double *cross = L + e*9;
        for (I k = 0; k < 9; ++k)
            cross[k] = 0;
        for (I u = 0; u < U; ++u) {
            const double *base = x + (e*U + begin[u])*C + u - begin[u];
            for (I c = 0; c < C; ++c) {
                sender[u][c] = base[c*(end[u] - begin[u])];
                for (I a = 0; a < 3; ++a)
                    mixed[a][u][c] = 0;
            }
        }
        for (I p = 0; p < P; ++p) {
            const I *s = paths + 4*p;
            const I d = s[3] - s[2];
            const double *radial = w + (e*P+p)*C;
            const double *dr = dw + (3*e*P+p)*C;
            double angular[3][C];
            for (I a = 0; a < 3; ++a)
                for (I c = 0; c < C; ++c)
                    angular[a][c] = 0;
            for (I v = s[2]; v < s[3]; ++v) {
                double adj[C];
                const double *gp = g + (e*V + s[2])*C + v - s[2];
                for (I c = 0; c < C; ++c)
                    adj[c] = gp[c*d];
                for (I a = 0; a < 3; ++a) {
                    double jac[C];
                    for (I c = 0; c < C; ++c)
                        jac[c] = 0;
                    for (I u = s[0]; u < s[1]; ++u) {
                        const double *k = coeff + (e*4*U + u)*V + v;
                        const double value = k[0], deriv = k[(a+1)*U*V];
                        for (I c = 0; c < C; ++c) {
                            const double z = deriv*radial[c] + value*dr[a*P*C+c];
                            jac[c] += sender[u][c]*z;
                            if (B)
                                mixed[a][u][c] += adj[c]*z;
                            angular[a][c] += deriv*(sender[u][c]*adj[c]);
                        }
                    }
                    double *out = J + ((e*3+a)*V + s[2])*C + v - s[2];
                    for (I c = 0; c < C; ++c)
                        out[c*d] = jac[c];
                }
            }
            for (I a = 0; a < 3; ++a)
                for (I b = 0; b < 3; ++b) {
                    double sum = 0;
                    for (I c = 0; c < C; ++c)
                        sum += angular[a][c]*dr[b*P*C+c];
                    cross[3*a+b] += sum;
                }
        }
        if (B)
            for (I a = 0; a < 3; ++a)
                for (I u = 0; u < U; ++u) {
                    double *out = B + ((e*3+a)*U + begin[u])*C + u - begin[u];
                    for (I c = 0; c < C; ++c)
                        out[c*(end[u]-begin[u])] = mixed[a][u][c];
                }
    }
    if (!finite_values(J,E*3*V*C) || (B && !finite_values(B,E*3*U*C)) ||
        !finite_values(L,E*9))
        return 3;
    return 0;
}

int mace_split(const double *x, const double *g, const double *w, const double *dw,
               const double *coeff, const I *paths, double *J, double *B, double *L,
               I E, I U, I V, I P, Team *team) {
    if (E < 1 || E > 4096)
        return 1;
    Split s = {x, g, w, dw, coeff, paths, J, B, L, U, V, P};
    return dispatch(team, E, split_edges, &s);
}

typedef struct {
    const double *x, *scalar, *vector;
    const I *src, *dst;
    double *out;
    I E, M;
} Scatter;

/* Partition by output slot, never by input edge. Even repeated destinations
 * and padding within one edge follow the original edge-major reduction. */
static int scatter_slots(const void *args, I start, I stop) {
    const Scatter *job = args;
    const I E = job->E, M = job->M, *src = job->src, *dst = job->dst;
    const double *x = job->x, *scalar = job->scalar, *vector = job->vector;
    double *restrict out = job->out;
    for (I e = 0; e < E; ++e) {
        const double *s = scalar + 128*e;
        const double *v = vector + 192*e;
        for (I m = 0; m < M; ++m) {
            const I slot = dst[e*M + m];
            if (slot < start || slot >= stop)
                continue;
            for (I a = 0; a < 3; ++a) {
                const double *u = x + ((src[e]*M + m)*3 + a)*320;
                double *y = out + (slot*3 + a)*192;
                for (I c = 0; c < 128; ++c)
                    y[c] += u[c]*s[c];
                for (I c = 0; c < 64; ++c) {
                    const double *h = u + 128 + 3*c;
                    y[128+c] += h[0]*v[c] + h[1]*v[64+c] + h[2]*v[128+c];
                }
            }
        }
    }
    return finite_values(out+start*3*192,(stop-start)*3*192) ? 0 : 5;
}

/* The two uvu paths have different multiplicities. The vector path sums
 * three consecutive input components in each of 64 independent channels.
 * Destination includes the receiver's offset in the padded image list. */
int nequip_scatter(const double *restrict x, const double *restrict scalar,
                   const double *restrict vector, const I *restrict src,
                   const I *restrict dst, double *restrict out,
                   I N, I E, I M, I slots, Team *team) {
    if (N < 1 || E < 1 || M < 1 || slots < 1 || N > 65536 || E > 65536 ||
        M > 65536 || slots > 65536 || N*M > 65536 || E*M > 1048576)
        return 1;
    for (I e = 0; e < E; ++e) {
        if (src[e] < 0 || src[e] >= N)
            return 2;
        for (I m = 0; m < M; ++m)
            if (dst[e*M + m] < 0 || dst[e*M + m] >= slots)
                return 3;
    }
    if (!finite_values(x,N*M*3*320) || !finite_values(scalar,E*128) ||
        !finite_values(vector,E*3*64))
        return 4;
    Scatter job = {x, scalar, vector, src, dst, out, E, M};
    return dispatch(team, slots, scatter_slots, &job);
}

typedef struct {
    const double *x, *kernel, *weight;
    const I *links, *paths;
    double *y;
    I U, V, P, count;
} Links;

/* The task containing the first link for a destination owns that entire
 * reduction. Balance the work by link count even for unequal fan-in. */
static int link_groups(const void *args, I start, I stop) {
    const Links *job = args;
    const I U = job->U, V = job->V, P = job->P, count = job->count;
    const I *links = job->links, *paths = job->paths;
    const double *x = job->x, *kernel = job->kernel, *weight = job->weight;
    double *restrict y = job->y;
    while (start && start < stop && links[3*start+2] == links[3*start-1])
        ++start;
    double tmp[3][9*C];
    for (I lo = start, hi; lo < stop; lo = hi) {
        const I target = links[3*lo+2];
        hi = lo+1;
        while (hi < count && links[3*hi+2] == target)
            ++hi;
        for (I p = 0; p < P; ++p) {
            const I *s = paths+4*p;
            const I d = s[3]-s[2];
            for (I a = 0; a < 3; ++a)
                for (I j = 0; j < d*C; ++j)
                    tmp[a][j] = 0;
            for (I k = lo; k < hi; ++k) {
                const I e = links[3*k], source = links[3*k+1];
                const double *w = weight+(e*P+p)*C;
                for (I u = s[0]; u < s[1]; ++u) {
                    const double *h = x+(source*3*U+u)*C;
                    for (I m = 0; m < d; ++m) {
                        const double coeff = kernel[(e*U+u)*V+s[2]+m];
                        for (I c = 0; c < C; ++c) {
                            const double value = coeff*w[c];
                            for (I a = 0; a < 3; ++a)
                                tmp[a][m*C+c] += h[a*U*C+c]*value;
                        }
                    }
                }
            }
            for (I a = 0; a < 3; ++a) {
                double *out = y+((target*3+a)*V+s[2])*C;
                for (I c = 0; c < C; ++c)
                    for (I m = 0; m < d; ++m)
                        out[c*d+m] += tmp[a][m*C+c];
            }
        }
    }
    return 0;
}

/* Transport every physical link feeding a representative site slot.
 * Links are stable-sorted by destination so all 3 x d x 128 partial sums
 * of one path stay local. A source is [direction, component, channel]. */
int mace_links(const double *restrict x, const double *restrict kernel,
               const double *restrict weight, const I *restrict links,
               const I *restrict paths, double *restrict y,
               I E, I U, I V, I P, I count, I sources, I targets, Team *team) {
    I begin[MAX_IN], end[MAX_IN];
    if (!layout(paths,P,U,V,begin,end) || E < 1 || E > 4096 ||
        count < 1 || count > 1048576 || sources < 1 || sources > 65536 ||
        targets < 1 || targets > 2048)
        return 1;
    for (I k = 0; k < count; ++k) {
        const I *r = links + 3*k;
        if (r[0] < 0 || r[0] >= E || r[1] < 0 || r[1] >= sources ||
            r[2] < 0 || r[2] >= targets || (k && r[2] < r[-1]))
            return 2;
    }
    if (!finite_values(x,sources*3*U*C) || !finite_values(kernel,E*U*V) ||
        !finite_values(weight,E*P*C))
        return 3;
    Links job = {x, kernel, weight, links, paths, y, U, V, P, count};
    int status = dispatch(team, count, link_groups, &job);
    if (status)
        return status;
    return finite_values(y,targets*3*V*C) ? 0 : 4;
}

/* Sorted scalar monomials of orders one to three. Different occurrences
 * of the same variable contribute separately. H stores half the Hessian
 * in the convention of the ordinary MACE site product. */
enum { D = 16 };

static void half_pair(double *H, I i, I j, const double *w, const double *other) {
    double *ij = H+(i*D+j)*C, *ji = H+(j*D+i)*C;
    for (I c = 0; c < C; ++c) {
        const double value = 0.5*w[c]*(other ? other[c] : 1.0);
        ij[c] += value;
        ji[c] += value;
    }
}

typedef struct {
    const double *x, *weight;
    const I *rule, *species;
    double *v, *J, *H;
    I outputs, terms;
} Monomials;

static int polynomial_sites(const void *args, I start, I stop) {
    const Monomials *job = args;
    const I outputs = job->outputs, terms = job->terms;
    const I *rule = job->rule, *species = job->species;
    const double *x = job->x, *weight = job->weight;
    double *restrict v = job->v, *restrict J = job->J, *restrict H = job->H;
    for (I t = start; t < stop; ++t) {
        const double *z = x+t*D*C;
        for (I m = 0; m < terms; ++m) {
            const I *r = rule+4*m;
            const I p = t*outputs+r[0], i = r[1], j = r[2], k = r[3];
            const double *w = weight+(species[t]*terms+m)*C;
            const double *a = z+i*C;
            double *value = v+p*C, *da = J+(p*D+i)*C;
            if (j == -1) {
                for (I c = 0; c < C; ++c) {
                    value[c] += w[c]*a[c];
                    da[c] += w[c];
                }
                continue;
            }
            const double *b = z+j*C;
            double *db = J+(p*D+j)*C, *half = H+p*D*D*C;
            if (k == -1) {
                for (I c = 0; c < C; ++c) {
                    value[c] += w[c]*a[c]*b[c];
                    da[c] += w[c]*b[c];
                    db[c] += w[c]*a[c];
                }
                half_pair(half,i,j,w,0);
            } else {
                const double *d = z+k*C;
                double *dd = J+(p*D+k)*C;
                for (I c = 0; c < C; ++c) {
                    const double u = w[c]*a[c];
                    value[c] += u*b[c]*d[c];
                    da[c] += w[c]*b[c]*d[c];
                    db[c] += u*d[c];
                    dd[c] += u*b[c];
                }
                half_pair(half,i,j,w,d);
                half_pair(half,i,k,w,b);
                half_pair(half,j,k,w,a);
            }
        }
    }
    I lo = start*outputs*C, size = (stop-start)*outputs*C;
    if (!finite_values(v+lo,size) || !finite_values(J+lo*D,size*D) ||
        !finite_values(H+lo*D*D,size*D*D))
        return 5;
    return 0;
}

int mace_monomials(const double *restrict x, const double *restrict weight,
                   const I *restrict rule, const I *restrict species,
                   double *restrict v, double *restrict J, double *restrict H,
                   I n, I outputs, I terms, I kinds, Team *team) {
    if (n < 1 || n > 128 || outputs < 1 || outputs > D ||
        terms < 1 || terms > 65536 || kinds < 1 || kinds > 128)
        return 1;
    for (I m = 0; m < terms; ++m) {
        const I *r = rule+4*m;
        if (r[0] < 0 || r[0] >= outputs || r[1] < 0 || r[1] >= D ||
            r[2] < -1 || r[2] >= D || r[3] < -1 || r[3] >= D ||
            (r[2] >= 0 && r[2] < r[1]) || (r[3] >= 0 && (r[2] < 0 || r[3] < r[2])))
            return 2;
    }
    for (I t = 0; t < n; ++t)
        if (species[t] < 0 || species[t] >= kinds)
            return 3;
    if (!finite_values(x,n*D*C) || !finite_values(weight,kinds*terms*C))
        return 4;
    Monomials job = {x, weight, rule, species, v, J, H, outputs, terms};
    return dispatch(team, n, polynomial_sites, &job);
}

/* One level of the same subgroup chain as Group.average. Grid contains the
 * identity contribution. Read all other images from a disjoint frozen copy.
 * Integer lifts follow the row-vector convention r W + b[j] - b[i]. */
int mace_lift(const double *restrict base, const I *restrict dims,
              const I *restrict pi, const I *restrict shift, const I *restrict W,
              const double *restrict sign, double *restrict grid,
              I n, I length, I ops) {
    if (n < 1 || n > 8 || ops < 1 || ops > 8 || length < 1 || length > 500000)
        return 1;
    I volume = 1;
    for (I a = 0; a < 3; ++a) {
        if (dims[a] < 1 || dims[a] > length || !(dims[a]&1))
            return 1;
        volume *= dims[a];
        if (volume > length)
            return 1;
    }
    if (volume*n*n != length)
        return 1;
    for (I g = 0; g < ops; ++g) {
        unsigned int seen = 0;
        for (I j = 0; j < n; ++j) {
            const I v = pi[g*n+j];
            if (v < 0 || v >= n || (seen & (1u<<v)))
                return 2;
            seen |= 1u<<v;
        }
        for (I j = 0; j < 3; ++j)
            if (sign[3*g+j] != 1.0 && sign[3*g+j] != -1.0)
                return 3;
    }
    /* Bounds checked before any signed integer products. */
    for (I j = 0; j < ops*n*3; ++j)
        if (shift[j] < -10000000 || shift[j] > 10000000)
            return 4;
    for (I j = 0; j < ops*9; ++j)
        if (W[j] < -10000000 || W[j] > 10000000)
            return 4;
    for (I slot = 0; slot < length; ++slot) {
        const double *v = base+9*slot;
        int active = 0;
        for (I k = 0; k < 9; ++k)
            active |= v[k] != 0;
        if (!active)
            continue;
        const I i = slot/(n*volume), j = slot%n;
        I r[3], index = slot/n%volume;
        for (I a = 2; a >= 0; --a) {
            r[a] = index%dims[a]-dims[a]/2;
            index /= dims[a];
        }
        for (I g = 0; g < ops; ++g) {
            const I *p = pi+g*n, *b = shift+3*g*n, *w = W+9*g;
            const double *q = sign+3*g;
            I cell = 0;
            for (I a = 0; a < 3; ++a) {
                const I t = r[0]*w[a]+r[1]*w[3+a]+r[2]*w[6+a]
                    +b[3*j+a]-b[3*i+a]+dims[a]/2;
                if (t < 0 || t >= dims[a])
                    return 5;
                cell = cell*dims[a]+t;
            }
            double *out = grid+9*((p[i]*volume+cell)*n+p[j]);
            for (I a = 0; a < 3; ++a)
                for (I b0 = 0; b0 < 3; ++b0)
                    out[3*a+b0] += q[a]*q[b0]*v[3*a+b0];
        }
    }
    return finite_values(grid,length*9) ? 0 : 6;
}
