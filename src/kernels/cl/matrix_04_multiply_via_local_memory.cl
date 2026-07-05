#ifdef __CLION_IDE__
#include <libgpu/opencl/cl/clion_defines.cl>
#endif

#include "../defines.h"
int f(int i,int j) {
    return i*16+(i+j)%16;
}
__attribute__((reqd_work_group_size(16, 16, 1)))
__kernel void matrix_04_multiply_via_local_memory(
                       __global const float* a, // rows=h x cols=k
                       __global const float* b, // rows=k x cols=w
                       __global       float* c, // rows=h x cols=w
                                unsigned int w,
                                unsigned int h,
                                unsigned int k)
{
    __local float mem1[256];
    __local float mem2[256];
    __local float mem3[256];
    int i=get_global_id(0); /// в одном warpе меняется i и немного l
    int l=get_global_id(1);
    int i1=get_local_id(0);
    int l1=get_local_id(1);
    int i2=i-i1;
    int l2=l-l1;
    mem3[f(l1,i1)]=0;
    for(int j2=0;j2<k;j2+=16) {
        mem1[f(l1,i1)]=a[(i2+l1)*k+(j2+i1)]; ///наполовину coalesced, и почти без bank conflicts
        mem2[f(l1,i1)]=b[(j2+l1)*w+(l2+i1)]; /// вроде так, тоже наполовину coalesced, и почти без bank conflicts
        barrier(CLK_LOCAL_MEM_FENCE);
        float res=0;
        for(int j1=0;j1<16;++j1) {
            res+=mem1[f(i1,j1)]*mem2[f(j1,l1)];
        }
        mem3[f(i1,l1)]+=res;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    /*if(l==239 && i==555) {
        printf("l1 = %d, i1 = %d, mem3[l1][i1] = %f \n",l1,i1,mem3[l1][i1]);
    }*/
    c[(i2+l1)*w+(l2+i1)]=mem3[f(l1,i1)]; ///этот вроде тоже наполовину coalesced
}
