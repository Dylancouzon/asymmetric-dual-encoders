// U31. Original token IDs feed both the lexical model and the frozen rule evaluator.
// The wrapper accepts only the verified local data files.
#include <cmath>
#include "masks.cpp"

constexpr int base_size=30522;
struct Assets {
    const int8_t *table;
    const float *weight;
    const int32_t *ptr,*piece,*bucket,*entry;
    const uint16_t *flags;
    const int8_t *extra;
    const float *scale;
    const int8_t *codes;
    const float *step;
    const int32_t *mapping;
    const uint32_t *offset;
    const Interval *ranges;
    const uint32_t *first;
    const float *values;
    int32_t bits;
};

static void add(float *v, const int8_t *row, float w) {
    for(int i=0;i<1024;i++) v[i]+=w*row[i];
}
static float magnitude(const float *v) {
    double s=0;
    for(int i=0;i<1024;i++) s+=double(v[i])*v[i];
    return std::sqrt(s);
}
static bool unit(float *v) {
    const float n=magnitude(v);
    if(!(n>0) || !std::isfinite(n)) return false;
    const float s=1.f/n;
    for(int i=0;i<1024;i++) v[i]*=s;
    return true;
}
static void lexical(const Assets& a,float *v,int k,float c) {
    if(k<base_size) {
        add(v,a.table+1024*k,a.weight[k]*c);
        return;
    }
    k-=base_size;
    if(a.bits==8) {
        add(v,a.extra+1024*k,a.scale[k]*c);
        return;
    }
    const uint8_t* data=reinterpret_cast<const uint8_t*>(a.extra+512*k);
    for(int g=0;g<16;g++){
        const auto step=c*a.scale[k*16+g];
        for(int j=0;j<32;j++){
            const unsigned x=data[32*g+j];
            v[64*g+2*j] += step*(int(x&15)-7);
            v[64*g+2*j+1] += step*(int(x>>4)-7);
        }
    }
}
static void accumulate(const Assets& a,float *v,int32_t *ids,int n){
    std::sort(ids,ids+n);
    for(int i=0;i<n;){
        int j=i+1;
        while(j<n && ids[j]==ids[i]) ++j;
        lexical(a,v,ids[i],std::sqrt(float(j-i)));
        i=j;
    }
}
static int match(const Assets& a,const int32_t *x,int n){
    unsigned h=0;
    for(int j=0;j<n;j++) h=(h*131+x[j])&65535;
    for(int j=a.bucket[h];j<a.bucket[h+1];j++){
        const int row=a.entry[j],start=a.ptr[row];
        if(a.ptr[row+1]-start==n && std::equal(x,x+n,a.piece+start)) return base_size+row;
    }
    return -1;
}

extern "C" int encode_words(const Assets* model,const int32_t* x,int n,float *out,int32_t *seg) {
    if(n<2 || n>512 || x[0]!=101 || x[n-1]!=102) return -1;
    for(int i=0;i<n;i++) if(x[i]<0 || x[i]>=base_size) return -2;
    auto& a=*model;
    struct Group { int left,size,count; };
    Group groups[256];
    int used=0,len=0;
    int32_t tokens[512];
    tokens[len++]=101;
    for(int i=1;i<n-1;){
        int j=i+1;
        while(j<n-1 && (a.flags[x[j]]&256)) ++j;
        if(j-i>=2){
            int bytes=0;
            bool alpha=true;
            for(int k=i;k<j;k++){
                int width=a.flags[x[k]]&255;
                bytes+=width;
                alpha&=width!=0;
            }
            if(alpha && bytes>=4 && bytes<=32){
                int hit=match(a,x+i,j-i);
                if(hit>=0){
                    tokens[len++]=hit;
                    i=j;
                    continue;
                }
                int l=0;
                for(;l<used;l++){
                    if(groups[l].size==j-i && std::equal(x+i,x+j,x+groups[l].left)){
                        groups[l].count++;
                        break;
                    }
                }
                if(l==used) groups[used++]={i,j-i,1};
            }
        }
        while(i<j) tokens[len++]=x[i++];
    }
    tokens[len++]=102;
    if(seg) std::copy(tokens,tokens+len,seg);
    std::fill(out,out+1024,0.f);
    accumulate(a,out,tokens,len);
    for(int l=0;l<used;l++){
        auto g=groups[l];
        int32_t ids[34]={101,102};
        std::copy(x+g.left,x+g.left+g.size,ids+2);
        float v[1024]={};
        accumulate(a,v,ids,g.size+2);
        const auto s=magnitude(v)*std::sqrt(float(g.count));
        auto adjust=[&](int k,float f){
            int pos=a.mapping[k];
            if(pos>=0) add(out,a.codes+pos*1024,a.step[pos]*f);
        };
        for(int j=0;j<g.size;j++) adjust(x[g.left+j],s/g.size);
        adjust(base_size+x[g.left],s*.5f);
        adjust(base_size+x[g.left+g.size-1],-s*.5f);
    }
    if(!unit(out)) return -3;
    int32_t ptr[]={0,n-2};
    float correction[1024];
    apply_rules(x+1,ptr,1,a.offset,a.ranges,a.first,a.values,correction);
    for(int i=0;i<1024;i++) out[i]+=correction[i];
    if(!unit(out)) return -4;
    return len;
}
