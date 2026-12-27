// FP64 image transport. The host derives and validates all links from Support.
// link[k] = (physical edge, previous image row, current image row), stable
// within a destination. No E x S x channels gather or angular product tensor.
// All tensor offsets involving features or Cartesian components are 64 bit.

extern "C" __global__ void transport(
        const double* __restrict__ x, const double* __restrict__ basis,
        const double* __restrict__ weights, const int* __restrict__ link,
        const int* __restrict__ ptr, const int* __restrict__ work,
        double* __restrict__ out, int fin, int fout, int nbasis, int nw, int first) {
    // The physical ordering of the output irreps can differ from weight order.
    const int *p = work + blockIdx.y * 8;
    const int src = p[0], dst = p[1], win = p[2], angular = p[3];
    const int di = p[4], d = p[5], f = p[6] + threadIdx.x;
    if (f >= p[7]) return;
    const int target = first + blockIdx.x;
    const int c = f/d, v = f - c*d;
    double rx = 0., ry = 0., rz = 0.;
    for (int k=ptr[target]; k<ptr[target+1]; ++k) {
        const int edge = link[3LL*k], row = link[3LL*k+1];
        const double *u = x + 3LL*row*fin + src + c*di;
        const double *a = basis + (long long)edge*nbasis + angular + v;
        const double w = weights[(long long)edge*nw + win + c];
        double sx = 0., sy = 0., sz = 0.;
        #pragma unroll 2
        for (int h=0; h<di; ++h) {
            const double value = a[h*d];
            sx += u[h] * value;
            sy += u[fin+h] * value;
            sz += u[2LL*fin+h] * value;
        }
        rx += w*sx;
        ry += w*sy;
        rz += w*sz;
    }
    double *m = out + 3LL*blockIdx.x*fout + dst + f;
    m[0] += rx;
    m[fout] += ry;
    m[2LL*fout] += rz;
}

// nqscatter.cu, with host-built segments and three directions per
// block. The specialized native probes already incorporate the radial weights.
__device__ __forceinline__ double scalar_term(const double *x, const double *w, int c) {
    if (c < 128) return __dmul_rn(x[c],w[c]);
    const double *p = x + 128 + 3*(c-128);
    return __dadd_rn(__dadd_rn(__dmul_rn(p[0], w[c]), __dmul_rn(p[1], w[c+192])),
                     __dmul_rn(p[2], w[c+384]));
}
extern "C" __global__ void scalar_image(
        const double* __restrict__ x, const double* __restrict__ weights,
        const int* __restrict__ link, const int* __restrict__ ptr,
        double* __restrict__ out, int first) {
    const int c = threadIdx.x, target = first + blockIdx.x;
    double *m = out + 576LL*blockIdx.x + c;
    double a=m[0],b=m[192],d=m[384];
    for (int k=ptr[target]; k<ptr[target+1]; ++k) {
        const double *w=weights+576LL*link[3LL*k];
        const double *u=x+960LL*link[3LL*k+1];
        a=__dadd_rn(a,scalar_term(u,w,c));
        b=__dadd_rn(b,scalar_term(u+320,w,c));
        d=__dadd_rn(d,scalar_term(u+640,w,c));
    }
    m[0]=a; m[192]=b; m[384]=d;
}

// Mixed curvature uses the *original* sender channels. As in v0.6.1 OMAT,
// the transpose is supplied by quadratic polarization, hence the factor 2.
extern "C" __global__ void mixed(
        const double * __restrict__ b, const double * __restrict__ prev,
        const int * __restrict__ link, const long long * __restrict__ ends,
        const long long * __restrict__ right, double * __restrict__ grid,
        int width, double sign) {
    const int *p=link+3LL*blockIdx.x;
    const int lane=threadIdx.x, r=threadIdx.y;
    const double *u=b+(3LL*p[0]+r)*width;
    const double *v=prev+3LL*p[1]*width;
    double d[3]={0.,0.,0.};
    for (int i=lane; i<width; i+=32) {
        double a=u[i];
        #pragma unroll
        for(int t=0;t<3;++t) d[t]+=a*v[(long long)t*width+i];
    }
    #pragma unroll
    for(int h=16;h;h/=2) {
        #pragma unroll
        for(int t=0;t<3;++t) d[t]+=__shfl_down_sync(0xffffffff,d[t],h);
    }
    if (lane==0) {
        long long a=ends[2LL*p[0]]+right[p[2]];
        long long c=ends[2LL*p[0]+1]+right[p[2]];
        #pragma unroll
        for(int t=0;t<3;++t) {
            atomicAdd(grid+9*a+3*r+t,2.*sign*d[t]);
            atomicAdd(grid+9*c+3*r+t,-2.*sign*d[t]);
        }
    }
}

// Generalization of perf04/layout.cu. Read the original (B,3L,3R) product
// tile directly. Never materialize the pair index matrix or a transposed copy.
extern "C" __global__ void scatter(
        double * __restrict__ grid, const long long * __restrict__ left,
        const long long * __restrict__ right, const double * __restrict__ y,
        int l3, int r3, int ld, int stride, int sl, int sr, double scale) {
    const int row = blockIdx.y, col = blockIdx.x*blockDim.x+threadIdx.x;
    const int b=blockIdx.z;
    if (row<l3 && col<r3) {
        long long cell=left[(long long)b*sl+row/3]+right[(long long)b*sr+col/3];
        double v=y[(long long)b*stride+(long long)row*ld+col];
        atomicAdd(grid+9*cell+(row%3)*3+col%3,scale*v);
    }
}

// A single block scans one translation slab. Preserve any nonzero, including
// subnormals, and report nonfinite values before masking or polarization.
extern "C" __global__ void active_slabs(
        const double* __restrict__ g, int* __restrict__ flags, int n, int slabs) {
    const int t=blockIdx.x;
    int any=0, bad=0;
    for (long long k=threadIdx.x;k<9LL*n*n;k+=blockDim.x) {
        const long long row=k/(9LL*n);
        const double v=g[(row*slabs+t)*9LL*n+(k-row*9LL*n)];
        any |= v!=0.;
        bad |= !isfinite(v);
    }
    int keep=__syncthreads_or(any);
    int invalid=__syncthreads_or(bad);
    if (!threadIdx.x) flags[t]=invalid ? -1 : keep;
}

extern "C" __global__ void polarize(
        const double * __restrict__ grid, const int * __restrict__ sel,
        double * __restrict__ out, int n, int slabs, int elems) {
    const long long t=blockIdx.x*256LL+threadIdx.x;
    if(t>=elems) return;
    const int d=3*n, col=t%d, row=(t/d)%d, s=sel[t/d/d];
    const int i=row/3,j=col/3,a=row%3,b=col%3;
    const long long f=(((long long)i*slabs+s)*n+j)*9+3*a+b;
    const long long r=(((long long)j*slabs+(slabs-1-s))*n+i)*9+3*b+a;
    out[t]=.5*(grid[f]+grid[r]);
}
