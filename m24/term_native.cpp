// U57. One tokenizer, one lexical pass, bounded term interactions, scalar threshold trees.
#include "native_public.cpp"
#include <cstring>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

struct Terms {
    Assets lex;
    const uint8_t *centers,*rest;
    const float *scale,*residual,*alpha,*features;
    const int32_t *tree;
    const double *threshold,*bias;
    const uint8_t *tags;
};

constexpr int limit=32,dim=1024,width=56;
static float dot(const float *a,const float *b) {
#if defined(__ARM_NEON)
    float32x4_t u=vdupq_n_f32(0),v=u,s=u,t=u;
    for(int j=0;j<dim;j+=16) {
        u=vfmaq_f32(u,vld1q_f32(a+j),vld1q_f32(b+j));
        v=vfmaq_f32(v,vld1q_f32(a+j+4),vld1q_f32(b+j+4));
        s=vfmaq_f32(s,vld1q_f32(a+j+8),vld1q_f32(b+j+8));
        t=vfmaq_f32(t,vld1q_f32(a+j+12),vld1q_f32(b+j+12));
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(u,v),vaddq_f32(s,t)));
#else
    float x=0.f;
    for(int j=0;j<dim;j++) x+=a[j]*b[j];
    return x;
#endif
}
static bool unit(float *a) {
    const float norm=magnitude(a);
    if(!std::isfinite(norm)) return false;
    const float scale=1.f/std::max(norm,1.e-9f);
    for(int j=0;j<dim;j++) a[j]*=scale;
    return true;
}
static void probe(const Terms& m,int id,const float *a,float *b) {
    const bool first=id<base_size;
    const int k=first?id:id-base_size;
    const float *step=(first?m.scale:m.residual)+16*k;
    if(first || m.lex.bits==4){
        const uint8_t *p=(first?m.centers:m.rest)+512*k;
        for(int j=0;j<512;j++){
            b[2*j]=step[j/32]*((p[j]&15)-7);
            b[2*j+1]=step[j/32]*((p[j]>>4)-7);
        }
    } else {
        const auto *p=m.rest+256*k;
        for(int j=0;j<256;j++){
            for(int r=0;r<4;r++){
                b[4*j+r]=m.alpha[k]*a[4*j+r]+step[j/16]*(2*((p[j]>>(2*r))&3)-3);
            }
        }
    }
}
static float predict_term(const Terms& m,const float *x,int side){
    double pred=m.bias[side];
    for(int j=0;j<64;j++){
        const int start=(64*side+j)*61;
        int pos=0;
        for(int depth=0;depth<=6;depth++){
            const int p=start+pos;
            const auto *node=m.tree+3*p;
            if(node[0]<0){
                pred+=m.threshold[p];
                break;
            }
            pos=node[x[node[0]]<=m.threshold[p]?1:2];
        }
    }
    return float(pred);
}

extern "C" int encode_terms(const Terms *model,const int32_t *ids,int n,float *out,int32_t *seg,
                            float *xlog,float *clog,float *base){
    const auto& m=*model;
    int32_t tmp[512];
    if(!seg) seg=tmp;
    int size=encode_public(&m.lex,ids,n,out,seg);
    if(size<0) return size;
    if(base) std::copy_n(out,dim,base);
    if(size<=2) return size;
    int k=0,keys[limit],first[limit],last[limit],counts[limit]={},order[512];
    const int len=size-2;
    float total=0.f,peak=0.f,sum=0.f,maxnorm=0.f;
    for(int i=0;i<len;i++){
        const int id=seg[i+1];
        int j=0;
        while(j<k && keys[j]!=id) ++j;
        const auto *z=m.features+23*id;
        total+=z[4];peak=std::max(peak,z[4]);
        if(j==k){
            if(k==limit) return size;
            keys[k]=id;
            first[k++]=i;
            sum+=z[0];
            maxnorm=std::max(maxnorm,z[0]);
        }
        order[i]=j;last[j]=i;counts[j]++;
    }
    alignas(64) float a[limit][dim],b[limit][dim];
    float ga[limit][limit],gb[limit][limit],cross[limit][limit];
    for(int i=0;i<k;i++){
        std::fill_n(a[i],dim,0.f);
        lexical(m.lex,a[i],keys[i],1.f);
        if(!unit(a[i])) return -5;
        probe(m,keys[i],a[i],b[i]);
        if(!unit(b[i])) return -6;
        ga[i][i]=gb[i][i]=0;
        for(int j=0;j<i;j++){
            ga[j][i]=ga[i][j]=dot(a[i],a[j]);
            gb[j][i]=gb[i][j]=dot(b[i],b[j]);
        }
    }
    for(int i=0;i<k;i++) for(int j=0;j<k;j++) cross[i][j]=dot(a[i],b[j]);
    float v[dim]={},t[dim]={};
    for(int i=0;i<k;i++){
        float x[width];
        std::copy_n(m.features+23*keys[i],23,x);
        const int left=order[std::max(0,first[i]-1)],right=order[std::min(len-1,last[i]+1)];
        x[23]=len;x[24]=k;x[25]=(m.tags[seg[1]]&1)!=0;x[26]=(m.tags[seg[len]]&2)!=0;
        x[27]=total;x[28]=peak;x[29]=sum/k;x[30]=maxnorm;
        x[31]=counts[i];x[32]=first[i];x[33]=len-1-last[i];
        x[34]=float(first[i])/len;x[35]=float(last[i])/len;
        for(int h=0;h<2;h++){
            float *g=h?gb[i]:ga[i];
            float *d=x+36+8*h;
            d[0]=dot(h?b[i]:a[i],out);
            d[1]=d[2]=d[3]=0;
            for(int j=0;j<k;j++){
                d[1]+=g[j];d[2]=std::max(d[2],g[j]);d[3]=std::min(d[3],g[j]);
            }
            d[4]=g[left];d[5]=g[right];d[6]=g[order[0]];d[7]=g[order[len-1]];
        }
        x[52]=x[53]=0;
        for(int j=0;j<k;j++){x[52]+=cross[i][j];x[53]+=cross[j][i];}
        x[54]=cross[i][left];x[55]=cross[i][right];
        float u=predict_term(m,x,0),w=predict_term(m,x,1);
        if(xlog) std::copy_n(x,width,xlog+i*width);
        if(clog){clog[2*i]=u;clog[2*i+1]=w;}
        for(int j=0;j<dim;j++){v[j]+=u*a[i][j];t[j]+=w*b[i][j];}
    }
    for(int j=0;j<dim;j++) out[j]=(out[j]+v[j])+t[j];
    if(!unit(out)) return -7;
    return size;
}
