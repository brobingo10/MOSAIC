// Adapted from Worker 04, perf04/{small_spectrum,scalecheck}.cu.
// Independent small Hermitian eigenvalues. The host checks precision,
// dimensions and finite Hermiticity before launching exactly one warp per q.
// Only eigenvalues are needed. Off-diagonal phases are gauged away after
// unitary tridiagonalization. No matrix or branch is dropped.
__device__ __forceinline__ double warp_sum(double x) {
    #pragma unroll
    for (int j=16;j>0;j/=2) x+=__shfl_xor_sync(0xffffffff,x,j);
    return x;
}
__device__ __forceinline__ double warp_max(double x) {
    #pragma unroll
    for (int j=16;j>0;j/=2) x=fmax(x,__shfl_xor_sync(0xffffffff,x,j));
    return x;
}
__device__ __forceinline__ double2 scaled(double2 x, double f) {
    return make_double2(x.x*f,x.y*f);
}
__device__ __forceinline__ double real_dot(double2 x,double2 y) {
    return x.x*y.x+x.y*y.y;
}
__device__ __forceinline__ double imag_outer(double2 x,double2 y) {
    return x.y*y.x-x.x*y.y;
}

extern "C" __global__ void small_spectrum(const double2 *input, double *output, int n) {
    __shared__ double2 a[32][32],v[32],w[32];
    __shared__ double d[32],e[32],ee[32];
    const int i=threadIdx.x;
    input+=blockIdx.x*n*n;
    output+=blockIdx.x*n;
    double size=0.;
    bool diagonal=true;
    const double2 zero=make_double2(0.,0.);
    // A(i,j) lives at a[j][i]. Each active lane owns exactly one row.
    for (int j=0;j<n;++j) {
        double2 z=(i<n ? input[j*n+i] : zero);
        if (i<n) a[i][j]=z;
        if (i!=j && (z.x!=0. || z.y!=0.)) diagonal=false;
        size=fmax(size,fmax(fabs(z.x),fabs(z.y)));
    }
    size=warp_max(size);
    __syncwarp();
    // Exact repeated, zero and widely separated diagonal values. Break
    // ties by index, so each output has a single owner.
    if (__all_sync(0xffffffff,diagonal)) {
        if (i<n) {
            double value=a[i][i].x;
            int rank=0;
            for (int j=0;j<n;++j) {
                double other=a[j][j].x;
                rank+=(other<value || (other==value && j<i));
            }
            output[rank]=value;
        }
        return;
    }
    if (i<n) {
        for (int j=0;j<n;++j) {
            a[j][i].x/=size;
            a[j][i].y/=size;
        }
    }
    e[i]=0.;
    __syncwarp();

    for (int k=0;k<n-1;++k) {
        const bool live=(i>k && i<n);
        const double2 x=live ? a[k][i] : zero;
        const double mag=warp_max(fmax(fabs(x.x),fabs(x.y)));
        if (mag==0.) continue;
        const double2 y=make_double2(x.x/mag,x.y/mag);
        const double norm=sqrt(warp_sum(real_dot(y,y)));
        const double ax=__shfl_sync(0xffffffff,hypot(y.x,y.y),k+1);
        double2 b=y;
        if (i==k+1) {
            const double2 phase=(ax==0. ? make_double2(1.,0.) :
                                     make_double2(y.x/ax,y.y/ax));
            b.x+=norm*phase.x;
            b.y+=norm*phase.y;
            e[k]=norm*mag;
        }
        const double2 vi=scaled(b,1./sqrt(2.*norm*(norm+ax)));
        v[i]=vi;
        __syncwarp();
        double2 u=zero;
        if (live) {
            for (int j=k+1;j<n;++j) {
                const double2 z=a[j][i],t=v[j];
                u.x+=z.x*t.x-z.y*t.y;
                u.y+=z.x*t.y+z.y*t.x;
            }
        }
        const double beta=warp_sum(real_dot(vi,u));
        const double2 wi=make_double2(2.*(u.x-beta*vi.x),2.*(u.y-beta*vi.y));
        w[i]=wi;
        __syncwarp();
        if (live) {
            for (int j=k+1;j<n;++j) {
                double2 z=a[j][i];
                z.x-=real_dot(vi,w[j])+real_dot(wi,v[j]);
                z.y-=imag_outer(vi,w[j])+imag_outer(wi,v[j]);
                a[j][i]=z;
            }
        }
        __syncwarp();
    }
    d[i]=(i<n ? a[i][i].x : 0.);
    ee[i]=e[i]*e[i];
    __syncwarp();
    const double row=e[i]+(i==0 ? 0. : e[i-1]);
    double low=-warp_max(i<n ? row-d[i] : -1.e80);
    double high=warp_max(i<n ? row+d[i] : -1.e80);
    if (i>=n) return;
    // One ordered eigenvalue per lane. At poles, use a small negative
    // pivot. The coefficients have been scaled by the maximum component.
    for (int step=0;step<64;++step) {
        const double z=0.5*(low+high);
        if (z==low || z==high) break;
        double p=d[0]-z;
        if (fabs(p)<1.e-290) p=-1.e-290;
        int count=(p<0.);
        for (int j=1;j<n;++j) {
            p=(d[j]-z)-ee[j-1]/p;
            if (fabs(p)<1.e-290) p=-1.e-290;
            count+=(p<0.);
        }
        if (count<=i) low=z;
        else high=z;
    }
    output[i]=size*(0.5*(low+high));
}


// Exactly one lane owns each unordered pair within the newly uploaded copy.
// Test both original orientations before averaging. No inter-block dependence.
extern "C" __global__ void scalecheck(
        double2 *h, const double *scale, int *bad, int n, int elems) {
    int t=blockIdx.x*256+threadIdx.x;
    if(t>=elems) return;
    int i=(t/n)%n, j=t%n;
    if(i<j) return;
    int u=t+(j-i)*(n-1);
    double a=scale[i], b=scale[j];
    double2 x=h[t], y=h[u];
    double xr=__dmul_rn(__dmul_rn(x.x,a),b);
    double xi=__dmul_rn(__dmul_rn(x.y,a),b);
    double yr=__dmul_rn(__dmul_rn(y.x,b),a);
    double yi=__dmul_rn(__dmul_rn(y.y,b),a);
    double gap=hypot(xr-yr,xi+yi);
    double lim=__dadd_rn(1.e-8,__dmul_rn(1.e-11,fmin(hypot(xr,xi),hypot(yr,yi))));
    double re=__dmul_rn(__dadd_rn(xr,yr),.5);
    double im=__dmul_rn(xi-yi,.5);
    if(!(gap<=lim && isfinite(re) && isfinite(im)))
        atomicExch(bad,1);
    h[t]=make_double2(re,im);
    if(t!=u) h[u]=make_double2(re,-im);
}
