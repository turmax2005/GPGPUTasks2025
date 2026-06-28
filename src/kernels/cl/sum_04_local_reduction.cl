#ifdef __CLION_IDE__
#include <libgpu/opencl/cl/clion_defines.cl>
#endif

#include "../defines.h"

#define WARP_SIZE 32

__attribute__((reqd_work_group_size(GROUP_SIZE, 1, 1)))
__kernel void sum_04_local_reduction(__global const uint* a,
                                     __global       uint* b,
                                            unsigned int  n)
{
    // Подсказки:
    const uint index = get_global_id(0);
    const uint local_index = get_local_id(0);
    unsigned int n1=n/LOAD_K_VALUES_PER_ITEM;
    uint l,r,step;
    if(index<n1) {l=index;step=n1;r=index+LOAD_K_VALUES_PER_ITEM*step;}
    else {l=LOAD_K_VALUES_PER_ITEM*n1;r=n;step=1;}
    uint sum=0;
    for(uint i=l;i!=r;i+=step) {
        sum+=a[i];
    }
    b[index]=sum;
}
