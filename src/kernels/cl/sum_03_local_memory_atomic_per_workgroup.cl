#ifdef __CLION_IDE__
#include <libgpu/opencl/cl/clion_defines.cl>
#endif

#include "../defines.h"

__attribute__((reqd_work_group_size(GROUP_SIZE, 1, 1)))
__kernel void sum_03_local_memory_atomic_per_workgroup(__global const uint* a,
                                                       __global       uint* sum,
                                                       const unsigned int n)
{
    // Подсказки:
    const uint index = get_global_id(0);
    const uint local_index = get_local_id(0);
    __local uint local_data[GROUP_SIZE]; ///он не инициализирован нулями вроде как!
    uint oursum=0;
    uint n1=n/LOAD_K_VALUES_PER_ITEM;
    for(uint i=0;i<LOAD_K_VALUES_PER_ITEM;++i) {
        oursum+=a[i*n1+index];
    }
    local_data[local_index]=oursum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if(local_index==0){
        uint all_sum=0;
        for(int i=0;i<GROUP_SIZE && i+index<n1;++i) {
            all_sum+=local_data[i];
        }
        atomic_add(sum,all_sum);
    }
    // TODO
}
