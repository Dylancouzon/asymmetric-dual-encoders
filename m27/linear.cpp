// Trusted development instrumentation. Reuse the pinned M24 lexical decoder.
#include "../m24/term_native.cpp"

extern "C" int shift(const Terms *m, const int32_t *ids, int n, float *out) {
    if (n < 2 || n > 512 || ids[0]!=101 || ids[n-1]!=102) return -1;
    int32_t keys[512];
    std::copy_n(ids+1,n-2,keys);
    std::sort(keys,keys+n-2);
    int k=0, counts[512];
    for (int i=0;i<n-2;) {
        int j=i+1;
        while(j<n-2 && keys[j]==keys[i]) ++j;
        if(keys[i]<0 || keys[i]>=base_size+514460) return -2;
        keys[k]=keys[i]; counts[k]=j-i; k++;
        i=j;
    }
    alignas(64) float raw[dim]={},sum[dim]={},row[dim];
    std::fill_n(out,dim,0.f);
    if(!k) return 0;
    lexical(m->lex,raw,101,1.f);
    lexical(m->lex,raw,102,1.f);
    float mag[512];
    for(int i=0;i<k;i++) {
        std::fill_n(row,dim,0.f);
        lexical(m->lex,row,keys[i],1.f);
        mag[i]=std::max(magnitude(row),1.e-9f);
        float f=std::sqrt(float(counts[i]));
        for(int j=0;j<dim;j++) {
            sum[j]+=row[j]/mag[i];
            raw[j]+=row[j]*f;
        }
    }
    float norm=magnitude(raw);
    if(!(norm>0) || !std::isfinite(norm)) return -3;
    float scale=std::min(1.f,12.f/k)/3.f;
    for(int i=0;i<k;i++) {
        std::fill_n(row,dim,0.f);
        lexical(m->lex,row,keys[i],1.f);
        float delta=std::max(-1.f,-scale*(dot(row,sum)/mag[i]-1.f));
        float c=delta*std::sqrt(float(counts[i]))/norm;
        for(int j=0;j<dim;j++) out[j]+=row[j]*c;
    }
    return k;
}
