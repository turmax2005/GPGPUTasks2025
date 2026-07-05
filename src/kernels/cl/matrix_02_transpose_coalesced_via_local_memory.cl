#ifdef __CLION_IDE__
#include <libgpu/opencl/cl/clion_defines.cl> // helps IDE with OpenCL builtins
#endif

#include "../defines.h"

__attribute__((reqd_work_group_size(16, 16, 1)))
__kernel void matrix_02_transpose_coalesced_via_local_memory(
                       __global const float* matrix,            // w x h
                       __global       float* transposed_matrix, // h x w
                                unsigned int w, ///блин, тут строк h, а столбцов w, я наоборот бы обозначил, ох как сложно
                                unsigned int h)
{
    __local float mem[256];
    uint i=get_global_id(0); ///так, j от 0 до h-1, i от 0 до w-1, а у нас matrix h*w
    ///сначала меняется x, жесть!
    uint j=get_global_id(1); /// то есть в одной машинке разное i и почти одинаковое j
    uint j1=get_local_id(1);
    uint i1=get_local_id(0);
    uint i2=i/16;
    uint j2=j/16;
    float what=matrix[j*w+i]; ///наполовину coalesced доступ к памяти!
    mem[j1*16+(j1+i1)%16]=what; ///нету bank conflictа (ну то есть всего по два конфликтуют)
    barrier(CLK_LOCAL_MEM_FENCE);
    ///transposed_matrix[i2*16*h+j2*16+j1*h+i1]=matrix[(j2*16+i1)*w+(i2*16+j1)]=mem[i1*16+j1]
    transposed_matrix[i2*16*h+j2*16+j1*h+i1]=mem[i1*16+(j1+i1)%16]; ///нету bank conflictа, снова coalesced доступ
}
