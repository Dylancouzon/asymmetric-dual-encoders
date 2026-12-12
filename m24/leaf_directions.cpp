// Training-only instrumentation. The caller supplies validated, packed U57 rows.
#include "term_native.cpp"
extern "C" int directions(const Terms *m,const int32_t *ids,int n,float *out){
    for(int i=0;i<n;++i){
        auto a=out+i*dim*2;
        auto b=a+dim;
        std::fill_n(a,dim,0.f);
        lexical(m->lex,a,ids[i],1.f);
        if(!unit(a)) return -1;
        probe(*m,ids[i],a,b);
        if(!unit(b)) return -2;
    }
    return 0;
}
