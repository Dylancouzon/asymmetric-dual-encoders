// U49. Local static encoder. Call only through the validated trusted-file wrapper.
#include <algorithm>
#include <cmath>
#include <cstdint>

constexpr int base_size=30522;
struct Assets {
    const int8_t *table;
    const float *weight;
    const int8_t *original;
    const float *ow;
    const int32_t *ptr,*piece,*bucket,*entry;
    const uint16_t *flags;
    const uint8_t *extra;
    const float *scale,*projection;
    const int8_t *codes;
    const float *step;
    const int32_t *mapping;
    int32_t bits;
};

static void add(float *v,const int8_t *row,float f) {
    for(int j=0;j<1024;j++) v[j]+=f*row[j];
}
static float magnitude(const float *v) {
    double ss=0;
    for(int j=0;j<1024;j++) ss+=double(v[j])*v[j];
    return std::sqrt(ss);
}
static void base_sum(const Assets &a,float *v,int32_t *x,int n,float mult){
    std::sort(x,x+n);
    for(int i=0;i<n;){
        int j=i+1;
        while(j<n && x[j]==x[i]) ++j;
        add(v,a.original+1024*x[i],mult*std::sqrt(float(j-i))*a.ow[x[i]]);
        i=j;
    }
}
static void lexical(const Assets &a,float *v,int k,float c){
    if(k<base_size){
        add(v,a.table+k*1024,a.weight[k]*c);
        return;
    }
    k-=base_size;
    if(a.bits==2){
        int32_t ids[32];
        const int size=a.ptr[k+1]-a.ptr[k];
        std::copy_n(a.piece+a.ptr[k],size,ids);
        base_sum(a,v,ids,size,c*a.projection[k]);
        const auto *p=a.extra+256*k;
        for(int g=0;g<16;g++){
            const float step=a.scale[16*k+g]*c;
            for(int j=0;j<16;j++){
                const int x=p[g*16+j];
                for(int b=0;b<4;b++) v[64*g+4*j+b]+=step*(2*((x>>(2*b))&3)-3);
            }
        }
    } else {
        const auto *p=a.extra+512*k;
        for(int g=0;g<16;g++){
            const float step=a.scale[16*k+g]*c;
            for(int j=0;j<32;j++){
                const int x=p[32*g+j];
                v[64*g+2*j]+=step*((x&15)-7);
                v[64*g+2*j+1]+=step*((x>>4)-7);
            }
        }
    }
}
static int match(const Assets &a,const int32_t *x,int n){
    unsigned h=0;
    for(int j=0;j<n;j++) h=(h*131+x[j])&65535;
    for(int j=a.bucket[h];j<a.bucket[h+1];j++){
        const int r=a.entry[j],start=a.ptr[r];
        if(a.ptr[r+1]-start==n && std::equal(x,x+n,a.piece+start)) return base_size+r;
    }
    return -1;
}

extern "C" int encode_public(const Assets *model,const int32_t *x,int n,float *out,int32_t *seg){
    if(n<2 || n>512 || x[0]!=101 || x[n-1]!=102) return -1;
    for(int i=0;i<n;i++) if(x[i]<0 || x[i]>=base_size) return -2;
    const auto &a=*model;
    struct Group { int left,size,count; };
    Group groups[256];
    int used=0,len=0;
    int32_t tokens[512];
    tokens[len++]=101;
    for(int i=1;i<n-1;){
        int j=i+1;
        while(j<n-1 && (a.flags[x[j]]&256)) ++j;
        if(j-i>=2 && j-i<=32){
            int hit=match(a,x+i,j-i);
            if(hit>=0){
                tokens[len++]=hit;
                i=j;
                continue;
            }
            int letters=0;
            bool alpha=true;
            for(int k=i;k<j;k++){
                int count=a.flags[x[k]]&255;
                letters+=count;
                alpha&=count!=0;
            }
            if(alpha && letters>=4 && letters<=32){
                int p=0;
                for(;p<used;p++){
                    if(groups[p].size==j-i && std::equal(x+i,x+j,x+groups[p].left)){
                        groups[p].count++;
                        break;
                    }
                }
                if(p==used) groups[used++]={i,j-i,1};
            }
        }
        while(i<j) tokens[len++]=x[i++];
    }
    tokens[len++]=102;
    if(seg) std::copy_n(tokens,len,seg);
    std::fill_n(out,1024,0.f);
    std::sort(tokens,tokens+len);
    for(int i=0;i<len;){
        int j=i+1;
        while(j<len && tokens[i]==tokens[j]) ++j;
        lexical(a,out,tokens[i],std::sqrt(float(j-i)));
        i=j;
    }
    for(int p=0;p<used;p++){
        auto g=groups[p];
        int32_t term[34]={101,102};
        std::copy_n(x+g.left,g.size,term+2);
        float v[1024]={};
        base_sum(a,v,term,g.size+2,1.f);
        const float length=magnitude(v)*std::sqrt(float(g.count));
        auto adjust=[&](int k,float f){
            const int pos=a.mapping[k];
            if(pos>=0) add(out,a.codes+1024*pos,f*a.step[pos]);
        };
        for(int j=0;j<g.size;j++) adjust(x[g.left+j],length/g.size);
        adjust(base_size+x[g.left],length*.5f);
        adjust(base_size+x[g.left+g.size-1],-length*.5f);
    }
    const float magnitude_out=magnitude(out);
    if(!(magnitude_out>0) || !std::isfinite(magnitude_out)) return -3;
    const float inv=1.f/magnitude_out;
    for(int k=0;k<1024;k++) out[k]*=inv;
    return len;
}
