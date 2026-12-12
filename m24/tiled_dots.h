// D23 diagnostic. Included only in the scratch U57 translation unit on Apple Silicon.
#if !defined(__ARM_NEON)
#error D23 needs NEON
#endif
static inline void block(const float *a,const float *b,const float *c,const float *d,
                         float &ac,float &ad,float &bc,float &bd){
    float32x4_t x[4]={}, y[4]={}, z[4]={}, w[4]={};
    for(int p=0;p<dim;p+=16){
#pragma clang loop unroll(full)
        for(int j=0;j<4;j++){
            int k=p+4*j;
            auto r=vld1q_f32(a+k),s=vld1q_f32(b+k),t=vld1q_f32(c+k),u=vld1q_f32(d+k);
            x[j]=vfmaq_f32(x[j],r,t);
            y[j]=vfmaq_f32(y[j],r,u);
            z[j]=vfmaq_f32(z[j],s,t);
            w[j]=vfmaq_f32(w[j],s,u);
        }
    }
    auto reduce=[](const float32x4_t *v){
        return vaddvq_f32(vaddq_f32(vaddq_f32(v[0],v[1]),vaddq_f32(v[2],v[3])));
    };
    ac=reduce(x);ad=reduce(y);bc=reduce(z);bd=reduce(w);
}

static void gram(const float a[][dim],const float b[][dim],float g[][limit],int n,bool symmetric){
    int i=0;
    for(;i+1<n;i+=2){
        int j=0,stop=symmetric?i:n;
        for(;j+1<stop;j+=2){
            block(a[i],a[i+1],b[j],b[j+1],g[i][j],g[i][j+1],g[i+1][j],g[i+1][j+1]);
        }
        if(j<stop){
            g[i][j]=dot(a[i],b[j]);
            g[i+1][j]=dot(a[i+1],b[j]);
        }
        if(symmetric) g[i+1][i]=dot(a[i+1],b[i]);
    }
    if(i<n) for(int j=0;j<(symmetric?i:n);j++) g[i][j]=dot(a[i],b[j]);
    if(symmetric){
        for(int r=0;r<n;r++){
            g[r][r]=0.f;
            for(int c=0;c<r;c++) g[c][r]=g[r][c];
        }
    }
}
