// U53. Mixed forms use exact piece keys. Fallback magnitudes use original v1 rows.
#include "word_native.cpp"

struct Legacy {
    Assets rows;
    const int8_t *base;
    const float *scale;
};

extern "C" int legacy_query(const Legacy* model,const int32_t* x,int n,float *out,int32_t *seg) {
    if(n<2 || n>512 || x[0]!=101 || x[n-1]!=102) return -1;
    for(int i=0;i<n;i++) if(x[i]<0 || x[i]>=base_size) return -2;
    const auto& a=model->rows;
    Assets original=a;
    original.table=model->base;
    original.weight=model->scale;
    int32_t tokens[512]={101};
    int len=1;
    struct Group { int start,size,count; };
    Group missing[256];
    int used=0;
    for(int i=1;i<n-1;){
        int j=i+1;
        while(j<n-1 && (a.flags[x[j]]&256)) ++j;
        if(j-i>=2 && j-i<=32){
            int row=match(a,x+i,j-i);
            if(row>=0){
                tokens[len++]=row;
                i=j;
                continue;
            }
            int width=0;
            bool alpha=true;
            for(int k=i;k<j;k++){
                int w=a.flags[x[k]]&255;
                alpha&=w!=0;
                width+=w;
            }
            if(alpha && width>=4 && width<=32){
                int k=0;
                while(k<used && !(missing[k].size==j-i &&
                    std::equal(x+i,x+j,x+missing[k].start))) ++k;
                if(k==used) missing[used++]={i,j-i,0};
                ++missing[k].count;
            }
        }
        while(i<j) tokens[len++]=x[i++];
    }
    tokens[len++]=102;
    if(seg) std::copy(tokens,tokens+len,seg);
    std::fill(out,out+1024,0.f);
    accumulate(a,out,tokens,len);
    for(int i=0;i<used;i++){
        auto g=missing[i];
        int32_t ids[34]={101,102};
        std::copy(x+g.start,x+g.start+g.size,ids+2);
        float v[1024]={};
        accumulate(original,v,ids,g.size+2);
        auto s=magnitude(v)*std::sqrt(float(g.count));
        auto adjust=[&](int k,float f){
            int pos=a.mapping[k];
            if(pos>=0) add(out,a.codes+pos*1024,a.step[pos]*f);
        };
        for(int j=0;j<g.size;j++) adjust(x[g.start+j],s/g.size);
        adjust(base_size+x[g.start],s*.5f);
        adjust(base_size+x[g.start+g.size-1],-s*.5f);
    }
    if(!unit(out)) return -3;
    int32_t ptr[]={0,n-2};
    float correction[1024];
    apply_rules(x+1,ptr,1,a.offset,a.ranges,a.first,a.values,correction);
    for(int i=0;i<1024;i++) out[i]+=correction[i];
    if(!unit(out)) return -4;
    return len;
}
