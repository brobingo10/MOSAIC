// One block per Cartesian tangent. Keep both the density contribution
// and the full Hessian of every scalar times gated vector.
extern "C" __global__ void density_gate(
    const double* __restrict__ dm, const double* __restrict__ dd,
    const double* __restrict__ z, const double* __restrict__ az,
    const double* __restrict__ density,
    const int* __restrict__ gate, const int* __restrict__ vector,
    const double* __restrict__ G, const double* __restrict__ F,
    const double* __restrict__ R, const double* __restrict__ T,
    double* __restrict__ dg, double* __restrict__ left, double* __restrict__ right,
    int sites)
{
    constexpr int groups=384, width=2304, n=2688;
    __shared__ double dz[n], curv[width], partial[12];
    const int row=blockIdx.x, t=threadIdx.x;
    const int site=row%sites;
    z+=site*n;
    az+=site*n;
    G+=site*width;
    F+=site*width;
    R+=site*width;
    T+=site*width;
    const double d=density[site], change=dd[row];
    double scalar=0.0;
    #pragma unroll
    for(int j=0;j<7;++j){
        int u=t+j*groups;
        double x=(dm[row*n+u]-change*z[u])/d;
        dz[u]=x;
        scalar+=x*az[u];
    }
    #pragma unroll
    for(int j=16;j>0;j/=2) scalar+=__shfl_down_sync(0xffffffffu,scalar,j);
    if(!(t&31)) partial[t/32]=scalar;
    __syncthreads();
    if(t==0){
        double sum=0.;
        #pragma unroll
        for(int i=0;i<12;++i) sum+=partial[i];
        left[row*(groups+1)]=change/d;
        right[row*(groups+1)]=-2.*sum;
    }
    #pragma unroll
    for(int j=0;j<6;++j){
        const int u=t+j*groups;
        const double dx=dz[gate[u]],dy=dz[vector[u]];
        dg[row*width+u]=G[u]*dy+F[u]*dx;
        curv[u]=(2.*R[u])*dy+T[u]*dx;
    }
    __syncthreads();
    const int l=t/64, dim=2*l+1;
    const int start=64*l*l+(t%64)*dim;
    double sum=0.;
    for(int r=0;r<dim;++r) sum+=curv[start+r];
    left[row*(groups+1)+1+t]=dz[gate[start]];
    right[row*(groups+1)+1+t]=sum;
}
