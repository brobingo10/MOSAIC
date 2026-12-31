using I = long long;

// Each occurrence of a variable counts, including i == j. The output
// convention of OMAT is half the Hessian, with both ordered entries.
static __device__ __forceinline__ void pair_half(
        double* h, int i, int j, double scale) {
    atomicAdd(h+(16*i+j)*128, .5*scale);
    atomicAdd(h+(16*j+i)*128, .5*scale);
}

// One CTA per representative, angular output and sorted monomial. Every
// distinct permutation addresses the checkpoint's own U. Sum those rows
// before projecting on fitted species weights and differentiating.
extern "C" __global__ void reduce_monomials(
        const double* __restrict__ x, const I* __restrict__ kind,
        const int* __restrict__ rules,
        const double* u1, const double* u2, const double* u3,
        const double* w1, const double* w2, const double* w3,
        double* __restrict__ value, double* __restrict__ jac, double* __restrict__ half,
        int d1, int d2, int d3, int outputs) {
    const int t = blockIdx.y, c = threadIdx.x;
    const int *rule = rules + 10*blockIdx.x;
    const int o = rule[0], i = rule[1], j = rule[2], k = rule[3];
    const double* u = k>=0 ? u3 : j>=0 ? u2 : u1;
    const double* w = k>=0 ? w3 : j>=0 ? w2 : w1;
    const int cols = k>=0 ? d3 : j>=0 ? d2 : d1;
    __shared__ double sums[128];
    if (c<cols) {
        double sum = 0.;
        #pragma unroll
        for (int p=4;p<10;++p) {
            const int row = rule[p];
            if (row>=0) sum += u[row*cols+c];
        }
        sums[c] = sum;
    }
    __syncthreads();
    w += 128LL*cols*kind[t]+c;
    double tap = 0.;
    for (int p=0;p<cols;++p) tap += sums[p]*w[128*p];
    if (tap == 0.) return;
    const double *v = x + 16*128*t+c;
    const int pos = t*outputs+o;
    double *d = jac+pos*16*128+c, *h = half+pos*256*128+c;
    const double a = v[i*128], b = j>=0 ? v[j*128] : 1., z = k>=0 ? v[k*128] : 1.;
    atomicAdd(value+pos*128+c, tap*a*b*z);
    atomicAdd(d+i*128, tap*b*z);
    if (j>=0) {
        atomicAdd(d+j*128, tap*a*z);
        pair_half(h,i,j,tap*z);
    }
    if (k>=0) {
        atomicAdd(d+k*128, tap*a*b);
        pair_half(h,i,k,tap*b);
        pair_half(h,j,k,tap*a);
    }
}
