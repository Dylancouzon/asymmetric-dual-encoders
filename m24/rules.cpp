// Independent scalar boosted trees. No query-side embedding or matrix multiplication.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>
#include <atomic>

constexpr int depth=8, nodes=(1<<(depth+1)), trees=4, dim=1024;
constexpr int vocab=30522, width=vocab+8192+2048+32;
struct Node {int32_t test; float value;};
static_assert(sizeof(Node)==8);

template<class Emit>
void features(const int32_t *ids,int n,Emit emit){
    for(int i=0;i<n;i++){
        emit(ids[i]);
        if(i) emit(vocab+((uint32_t(ids[i-1])*2654435761u^uint32_t(ids[i])*2246822519u)&8191u));
    }
    if(n){
        emit(vocab+8192+(ids[0]&1023));
        emit(vocab+8192+1024+(ids[n-1]&1023));
    }
    emit(width-32+std::min(31,n));
}
struct Data {
    std::vector<std::vector<int>> feats;
    explicit Data(const int32_t *x,const int32_t *ptr,int n):feats(n){
        for(int i=0;i<n;i++){
            auto &f=feats[i];
            features(x+ptr[i],ptr[i+1]-ptr[i],[&](int k){f.push_back(k);});
            std::sort(f.begin(),f.end());
            f.erase(std::unique(f.begin(),f.end()),f.end());
        }
    }
};
struct Fit {
    const Data &data;
    std::vector<float> grad,sum;
    std::vector<int> idx,count,touched;
    Fit(const Data &data,int n):data(data),grad(n),sum(width),idx(n),count(width){}
    void grow(Node *root,int node,int lo,int hi){
        const int size=hi-lo;
        float total=0;
        for(int p=lo;p<hi;p++) total+=grad[idx[p]];
        int best=-1;
        float gain=0;
        if(node<(1<<depth) && size>=16){
            touched.clear();
            for(int p=lo;p<hi;p++){
                int i=idx[p];
                for(int k:data.feats[i]){
                    if(!count[k]++) touched.push_back(k);
                    sum[k]+=grad[i];
                }
            }
            for(int k:touched){
                int a=count[k],b=size-a;
                if(a>=8 && b>=8){
                    float diff=sum[k]-total*(float(a)/size);
                    float improvement=diff*diff/(float(a)*b);
                    if(improvement>gain){best=k;gain=improvement;}
                }
                count[k]=0;sum[k]=0;
            }
        }
        if(best<0){
            float value=0.5f*total/size;
            root[node]={-1,value};
            for(int p=lo;p<hi;p++) grad[idx[p]]-=value;
            return;
        }
        root[node]={best,0};
        int mid=std::partition(idx.begin()+lo,idx.begin()+hi,[&](int i){
            const auto &f=data.feats[i];
            return !std::binary_search(f.begin(),f.end(),best);
        })-idx.begin();
        grow(root,node*2,lo,mid);
        grow(root,node*2+1,mid,hi);
    }
};
extern "C" void train(const int32_t* ids,const int32_t* ptr,int n,const float* y,Node* out,int nt){
    Data data(ids,ptr,n);
    std::atomic<int> next{0};
    auto run=[&](){
        Fit f(data,n);
        while(true){
            int j=next++;
            if(j>=dim) return;
            for(int i=0;i<n;i++){f.idx[i]=i;f.grad[i]=y[j*n+i];}
            for(int k=0;k<trees;k++) f.grow(out+(j*trees+k)*nodes,1,0,n);
        }
    };
    std::vector<std::thread> pool;
    for(int i=0;i<nt;i++) pool.emplace_back(run);
    for(auto &t:pool) t.join();
}
extern "C" void predict(const int32_t* ids,const int32_t* ptr,int n,const Node* model,float* out){
    uint8_t bits[width]={};
    for(int i=0;i<n;i++){
        auto fill=[&](uint8_t b){
            features(ids+ptr[i],ptr[i+1]-ptr[i],[&](int k){bits[k]=b;});
        };
        fill(1);
        float ss=0;
        for(int j=0;j<dim;j++){
            float v=0;
            for(int k=0;k<trees;k++){
                const Node *root=model+(j*trees+k)*nodes;
                int p=1;
                while(root[p].test>=0) p=p*2+bits[root[p].test];
                v+=root[p].value;
            }
            ss+=v*v;out[j]=v;
        }
        (void)ss;
        out+=dim;
        fill(0);
    }
}
