// Private R10. Fixed 1024 dimensions and checked assets. No mutable shared state.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
namespace {
constexpr int D=1024, N=30522, H=32768;
struct Model {
    const int8_t *table;
    const float *scale;
    const uint16_t *flags;
    const int *mapping;
    const uint8_t *codes;
    const float *steps;
    const uint8_t *chars;
    const float *char_steps;
    const int *index;
    const uint8_t *cross;
    const float *cross_scale;
    const float *axes;
    const uint16_t *spelling;
    int width;
};
inline float dot(const float* a,const float* b) {
    float v=0;
    for(int j=0;j<D;j++) v+=a[j]*b[j];
    return v;
}
inline float norm(const float* a) { return std::sqrt(std::max(1.e-18f,dot(a,a))); }
inline void unit(float* a) {
    float s=1/norm(a);
    for(int j=0;j<D;j++) a[j]*=s;
}
inline void add4(float *out,const uint8_t* x,const float* scale,int key,float weight){
    const auto* p=x+key*(D/2);
    for(int b=0;b<16;b++) {
        float f=scale[16*key+b]*weight;
        for(int j=0;j<32;j++){
            int i=b*32+j;
            out[b*64+j] += f*(int(p[i]&15)-7);
            out[b*64+j+32] += f*(int(p[i]>>4)-7);
        }
    }
}
inline void add(float* out,const Model& m,int id,float f){
    if(m.width==4) {
        add4(out,reinterpret_cast<const uint8_t*>(m.table),m.scale,id,f);
        return;
    }
    f*=m.scale[id];
    auto p=m.table+id*D;
    for(int i=0;i<D;i++) out[i]+=f*p[i];
}
inline void adjust(float* out,const Model& m,int id,float f){
    int a=m.mapping[id];
    if(a>=0) add4(out,m.codes,m.steps,a,f);
}
struct Group { int start, size, count; bool code; };
void spelling(const Model& m,const unsigned char* input,int size,float* v) {
    // Signed features are reduced before normalization, including hash collisions.
    int16_t count[H]={};
    int keys[H];
    int used=0;
    auto at=[&](int i)->uint32_t{return i<0 ? 256 : i==size ? 257 : input[i];};
    for(int i=-1;i<size;i++){
        uint32_t h=at(i)+1;
        for(int j=i+1;j<=size && j<=i+4;j++){
            h=(h*16777619u)^(at(j)+1);
            uint32_t mix=(h^(h>>16))*2654435761u;
            int k=mix&(H-1);
            if(!count[k]) keys[used++]=k;
            count[k]+=(mix>>31)?-1:1;
        }
    }
    // A bucket can leave zero more than once. Count each surviving value once.
    float sq=0;
    alignas(64) float shift[D]={};
    for(int i=0;i<used;i++) {
        int k=keys[i], c=count[k];
        if(!c) continue;
        count[k]=0;
        sq+=float(c)*c;
        add4(shift,m.chars,m.char_steps,k,float(c));
    }
    float f=1/std::sqrt(std::max(sq,1.f));
    for(int j=0;j<D;j++) v[j]+=f*shift[j];
    unit(v);
}
}
extern "C" int encode27(const Model* model,const int* ids,int n,const unsigned char* input,int size,float* out){
    if(n<2 || n>512 || ids[0]!=101 || ids[n-1]!=102 || size<0 || size>8192) return -1;
    auto& m=*model;
    for(int i=0;i<n;i++) if(ids[i]<0 || ids[i]>=N) return -2;
    int keys[512],cnt[512],k=0;
    std::copy_n(ids+1,n-2,keys);
    std::sort(keys,keys+n-2);
    for(int i=0;i<n-2;){
        int j=i+1;
        while(j<n-2 && keys[j]==keys[i]) j++;
        keys[k]=keys[i];cnt[k++]=j-i;i=j;
    }
    std::fill_n(out,D,0.f);
    add(out,m,101,1); add(out,m,102,1);
    alignas(64) float row[D],sum[D]={},shift[D]={};
    float mag[512];
    for(int i=0;i<k;i++) {
        std::fill_n(row,D,0.f);
        add(row,m,keys[i],1);
        mag[i]=norm(row);
        float f=std::sqrt(float(cnt[i])), scale=1/mag[i];
        for(int j=0;j<D;j++){sum[j]+=row[j]*scale; out[j]+=row[j]*f;}
    }
    const float raw=norm(out);
    const float scale=std::min(1.f,12.f/std::max(1,k))/3.f;
    for(int i=0;i<k;i++) {
        std::fill_n(row,D,0.f);
        add(row,m,keys[i],1);
        float f=std::max(-1.f,(1-dot(row,sum)/mag[i])*scale)*std::sqrt(float(cnt[i]))/raw;
        for(int j=0;j<D;j++) shift[j]+=f*row[j];
    }
    Group groups[256];
    int used=0;
    for(int i=1;i<n-1;) {
        int j=i+1;
        while(j<n-1 && (m.flags[ids[j]]&256)) j++;
        if(j-i>1 && j-i<=32) {
            int chars=0;
            bool alpha=true;
            for(int p=i;p<j;p++){
                int len=m.flags[ids[p]]&255;
                chars+=len;alpha &= len>0;
            }
            bool code=false;
            if(m.cross){
                int total=0; bool good=true, digit=false;
                for(int p=i;p<j;p++){
                    int z=m.spelling[ids[p]];
                    total+=z&255;good &= (z&255)>0;digit |= (z&256)!=0;
                }
                code=good && total>=2 && total<=32 && (digit || total<=3);
            }
            if(code || (alpha && chars>=4 && chars<=32)) {
                int p=0;
                for(;p<used;p++) if(groups[p].size==j-i &&
                    std::equal(ids+i,ids+j,ids+groups[p].start)) {
                    groups[p].count++;break;
                }
                if(p==used) groups[used++]={i,j-i,1,code};
            }
        }
        i=j;
    }
    alignas(64) float extra[D]={};
    for(int i=0;i<used;i++) {
        auto g=groups[i];
        auto t=ids+g.start;
        std::fill_n(row,D,0.f);
        add(row,m,101,1); add(row,m,102,1);
        for(int j=0;j<g.size;j++){
            int repeats=std::count(t,t+g.size,t[j]);
            add(row,m,t[j],1/std::sqrt(float(repeats)));
        }
        float s=norm(row)*std::sqrt(float(g.count));
        if(g.code) {
            float coord[4]={};
            if(m.axes) for(int j=0;j<g.size;j++)
                for(int h=0;h<4;h++) coord[h]+=m.axes[4*t[j]+h];
            auto vote=[&](int key,float f){
                add4(extra,m.cross,m.cross_scale,m.index[key],f*s/raw);
            };
            for(int j=0;j<g.size;j++){
                vote(t[j],1.f/g.size);
                if(m.axes) for(int h=0;h<4;h++)
                    vote(t[j]+(h+2)*N,.5f*(coord[h]-m.axes[4*t[j]+h])/(g.size*(g.size-1)));
            }
            vote(t[0]+N,.5f);
            vote(t[g.size-1]+N,-.5f);
            continue;
        }
        for(int j=0;j<g.size;j++) adjust(out,m,t[j],s/g.size);
        adjust(out,m,N+t[0],s*.5f);
        adjust(out,m,N+t[g.size-1],-s*.5f);
    }
    unit(out);
    for(int j=0;j<D;j++) out[j]+=shift[j];
    unit(out);
    if(m.cross){
        for(int j=0;j<D;j++) out[j]+=extra[j];
        unit(out);
    }
    if(m.chars && k>0 && k<=32) spelling(m,input,size,out);
    return k;
}
