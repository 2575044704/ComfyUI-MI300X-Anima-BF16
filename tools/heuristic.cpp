#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <vector>
#include <cstdint>

struct Problem {
    hipblasLtHandle_t handle{};
    hipblasLtMatmulDesc_t desc{};
    hipblasLtMatmulPreference_t pref{};
    hipblasLtMatrixLayout_t a{}, b{}, c{};
    std::vector<hipblasLtMatmulHeuristicResult_t> algos;
    ~Problem(){
        if(c) hipblasLtMatrixLayoutDestroy(c);
        if(b) hipblasLtMatrixLayoutDestroy(b);
        if(a) hipblasLtMatrixLayoutDestroy(a);
        if(pref) hipblasLtMatmulPreferenceDestroy(pref);
        if(desc) hipblasLtMatmulDescDestroy(desc);
        if(handle) hipblasLtDestroy(handle);
    }
};

extern "C" int prepare(Problem** out, int m, int n, int k, int column, uint64_t workspace){
    Problem* p = new Problem();
    *out = p;
    auto trans = column ? HIPBLAS_OP_N : HIPBLAS_OP_T;
    if(hipblasLtCreate(&p->handle) ||
       hipblasLtMatmulDescCreate(&p->desc,HIPBLAS_COMPUTE_32F,HIP_R_32F) ||
       hipblasLtMatmulDescSetAttribute(p->desc,HIPBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)) ||
       hipblasLtMatrixLayoutCreate(&p->a,HIP_R_16BF,column?n:k,column?k:n,column?n:k) ||
       hipblasLtMatrixLayoutCreate(&p->b,HIP_R_16BF,k,m,k) ||
       hipblasLtMatrixLayoutCreate(&p->c,HIP_R_16BF,n,m,n) ||
       hipblasLtMatmulPreferenceCreate(&p->pref) ||
       hipblasLtMatmulPreferenceSetAttribute(p->pref,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&workspace,sizeof(workspace)))
        return -1;
    p->algos.resize(16);
    int count=0;
    auto status=hipblasLtMatmulAlgoGetHeuristic(p->handle,p->desc,p->a,p->b,p->c,p->c,p->pref,
                                                p->algos.size(),p->algos.data(),&count);
    return status ? -2 : count;
}
extern "C" int index_of(Problem* p,int i){return hipblaslt_ext::getIndexFromAlgo(p->algos[i].algo);}
extern "C" int run(Problem* p,int i,void* w,void* x,void* y,void* workspace,uint64_t bytes,hipStream_t stream){
    const float alpha=1,beta=0;
    return hipblasLtMatmul(p->handle,p->desc,&alpha,w,p->a,x,p->b,&beta,y,p->c,y,p->c,
                           &p->algos[i].algo,workspace,bytes,stream);
}
extern "C" void finish(Problem* p){delete p;}
