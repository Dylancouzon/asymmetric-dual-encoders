// S4. Private prototype for exactly one immutable D19 hash per process.
#include <mutex>
#include <cstring>
#include <array>
static uint64_t slot_bytes;
static std::mutex slot_lock;
template<class T,size_t width>
static T *fetch(const T *p, T (&row)[width]) {
    constexpr size_t ways=4;
    constexpr size_t sets=sizeof(row)==512 ? 1024 : 2048;
    struct Bucket {
        uint64_t keys[ways];
        unsigned hand;
        T data[ways][width];
    };
    static Bucket bins[sets]{};
    static const bool registered=[](){
        std::lock_guard<std::mutex> guard(slot_lock);
        slot_bytes+=sizeof(bins);
        return true;
    }();
    (void)registered;
    uint64_t offset=reinterpret_cast<uintptr_t>(p)-origin;
    uint64_t hash=(offset/sizeof(row))*UINT64_C(11400714819323198485);
    Bucket &b=bins[(hash>>32)%sets];
    {
        std::lock_guard<std::mutex> guard(slot_lock);
        for(unsigned i=0;i<ways;i++) if(b.keys[i]==offset+1){
            std::memcpy(row,b.data[i],sizeof(row));
            return row;
        }
    }
    disk_fetch(p,row);
    {
        std::lock_guard<std::mutex> guard(slot_lock);
        unsigned i=b.hand++%ways;
        std::memcpy(b.data[i],row,sizeof(row));
        b.keys[i]=offset+1;
    }
    return row;
}
extern "C" uint64_t slots_size(){
    std::lock_guard<std::mutex> guard(slot_lock);
    return slot_bytes;
}
