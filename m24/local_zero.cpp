// U29. Use only with the checked U16/U20 assets and split map.
#include <cmath>
#include "masks.cpp"

struct Model {
    const int8_t* table;
    const float* scale;
    const int32_t *split, *ids;
    const uint32_t* offset;
    const Interval* ranges;
    const uint32_t* first;
    const float* values;
    int32_t size;
};

static bool normalize(float* v) {
    double len = 0;
    for (int i=0;i<1024;i++) len+=double(v[i])*v[i];
    if (!(len>0) || !std::isfinite(len)) return false;
    const float mul=1.0/std::sqrt(len);
    for (int i=0;i<1024;i++) v[i]*=mul;
    return true;
}

extern "C" int encode_local(const Model* m, const int32_t* input, int len, float* out) {
    if (len<2 || len>512 || input[0]!=101 || input[len-1]!=102) return 1;
    int32_t original[510], sorted[512], count=0;
    for(int j=0;j<len;j++) {
        const int32_t k=input[j];
        if(k<0 || k>=m->size) return 2;
        sorted[j]=k;
        if(j==0 || j==len-1 || count>=510) continue;
        if(k<30522) original[count++]=k;
        else {
            const auto a=k-30522;
            for(int p=m->split[a];p<m->split[a+1] && count<510;p++) original[count++]=m->ids[p];
        }
    }
    std::sort(sorted,sorted+len);
    std::fill(out,out+1024,0.f);
    for(int j=0;j<len;) {
        const int k=sorted[j];
        int end=j+1;
        while(end<len && sorted[end]==k) end++;
        const float weight=std::sqrt(float(end-j))*m->scale[k];
        const int8_t* row=m->table+1024*k;
        for(int d=0;d<1024;d++) out[d]+=weight*float(row[d]);
        j=end;
    }
    if(!normalize(out)) return 3;
    const int32_t ptr[]={0,count};
    float correction[1024];
    apply_rules(original,ptr,1,m->offset,m->ranges,m->first,m->values,correction);
    for(int d=0;d<1024;d++) out[d]+=correction[d];
    return normalize(out) ? 0 : 4;
}
