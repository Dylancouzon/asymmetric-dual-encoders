// Ordered leaves with sparse feature-to-interval postings. Trusted checked U7 artifact only.
#include <cstdint>
#include <algorithm>
#include <cstring>
using Bits = unsigned __int128;
constexpr int slots = 4096;
struct Interval {uint16_t tree; uint8_t start, end;};
static_assert(sizeof(Interval)==4);
extern "C" void apply_rules(const int32_t *x, const int32_t *ptr, int n,
    const uint32_t *offset, const Interval *intervals, const uint32_t *first,
    const float *values, float *result){
    for (int i=0;i<n;i++){
        alignas(64) Bits valid[slots];
        std::memset(valid,0xff,sizeof(valid));
        auto set=[&](unsigned key){
            for (unsigned j=offset[key]; j<offset[key+1]; ++j){
                const auto &v=intervals[j];
                valid[v.tree]&=~((Bits(1)<<v.end)-(Bits(1)<<v.start));
            }
        };
        const int m=ptr[i+1]-ptr[i];
        if (m) {
            set(38714u+(x[ptr[i]]&1023));
            set(39738u+(x[ptr[i+1]-1]&1023));
        }
        set(40762u+std::min(m,31));
        for(int k=ptr[i]; k<ptr[i+1]; ++k){
            set(x[k]);
            if(k>ptr[i]) set(30522u+((uint32_t(x[k-1])*2654435761u^uint32_t(x[k])*2246822519u)&8191u));
        }
        for(int j=0;j<slots;j+=4){
            float v=0;
            for(int k=j;k<j+4;++k){
                const uint64_t lower=uint64_t(valid[k]);
                const unsigned loc=lower ? __builtin_ctzll(lower) : 64+__builtin_ctzll(uint64_t(valid[k]>>64));
                v+=values[first[k]+loc];
            }
            *result++=v;
        }
    }
}
