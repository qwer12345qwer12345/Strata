#include "iq4_cache.hpp"
#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <limits>
#include <new>
#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif
namespace strata::kernels::cpu::iq4 {
Expert::~Expert(){
#if defined(__linux__)
    if(base_)munmap(base_,mapped_);
#endif
}
Matrix Expert::matrix(int role) const noexcept {
    if(role<0||role>=3||!base_)return {};
    auto* q=static_cast<const Block*>(base_);
    auto* s=reinterpret_cast<const uint16_t*>(q+blocks_);
    return {q+offsets_[role],s+offsets_[role],shape_[role].n,shape_[role].rows};
}
size_t Cache::env_budget() noexcept {
    const char* p=std::getenv("STRATA_CPU_VNNI_CACHE_MIB");
    if(!p||!*p)return 0;
    for(const char* c=p;*c;++c)if(*c<'0'||*c>'9')return 0;
    char* end=nullptr;errno=0;unsigned long long n=std::strtoull(p,&end,10);
    if(errno||*end||n>std::numeric_limits<size_t>::max()/1048576)return 0;
    return size_t(n)*1048576;
}
unsigned Cache::env_min_hits() noexcept {
    const char* p=std::getenv("STRATA_CPU_VNNI_CACHE_MIN_HITS");
    if(!p||!*p)return 3;
    for(const char* c=p;*c;++c)if(*c<'0'||*c>'9')return 3;
    char* end=nullptr;errno=0;unsigned long n=std::strtoul(p,&end,10);
    return errno||*end||n==0||n>std::numeric_limits<unsigned>::max()?3:unsigned(n);
}
Cache::Cache(size_t budget,size_t slots,unsigned min_hits):budget_(budget),min_hits_(std::max(1u,min_hits)){
#if defined(__linux__)
    // Charge fixed metadata plus conservative per-entry control-block reserve.
    // This is a mapping + reserved metadata budget, not total process RSS.
    if(!supported(Isa::avx2))return;
    // Do not silently truncate the dense model key space.
    if(!slots||slots>budget/(sizeof(Entry)+512))return;
    try{entries_.resize(slots);
        if(entries_.capacity()>budget/(sizeof(Entry)+512)){std::vector<Entry>().swap(entries_);return;}
        used_=entries_.capacity()*(sizeof(Entry)+512);}
    catch(const std::bad_alloc&){budget_=0;}
#else
    (void)slots;
#endif
}
void Cache::clear(Entry& e){if(e.value)used_-=e.value->bytes();e=Entry{};}
void Cache::reap(Entry& e){if(e.retired&&(!e.value||e.value.use_count()==1))clear(e);}
void Cache::retire_locked(Entry& e){e.retired=true;e.hits=0;reap(e);}
void Cache::retire(uint64_t key){std::lock_guard<std::mutex> lock(mu_);if(key<entries_.size())retire_locked(entries_[size_t(key)]);}
void Cache::retire_resident(uint64_t first,const int32_t* resident,size_t n){
    if(!resident||first>=entries_.size())return;
    std::lock_guard<std::mutex> lock(mu_);
    n=std::min(n,entries_.size()-size_t(first));
    for(size_t i=0;i<n;++i)if(resident[i]>=0)retire_locked(entries_[size_t(first)+i]);
}
Cache::Lease Cache::lookup(uint64_t key){
    if(key>=entries_.size())return {};
    std::lock_guard<std::mutex> lock(mu_);Entry& e=entries_[size_t(key)];reap(e);
    if(e.retired||!e.value)return {};
    e.stamp=++clock_;if(e.hits<std::numeric_limits<unsigned>::max())++e.hits;
    return e.value;
}
size_t Cache::charged() const {std::lock_guard<std::mutex> lock(mu_);return used_;}
Cache::Lease Cache::acquire(uint64_t key,const Shape (&shape)[3],Build build,void* ctx){
#if defined(__linux__)
    if(key>=entries_.size()||!build)return {};
    size_t blocks=0,offsets[3];
    for(int i=0;i<3;++i){if(shape[i].n<=0||shape[i].n%128||shape[i].rows<=0)return {};
        size_t n=size_t(shape[i].n/128),r=size_t(shape[i].rows);
        if(r>(std::numeric_limits<size_t>::max()-blocks)/n)return {};
        offsets[i]=blocks;blocks+=n*r;
    }
    long page0=sysconf(_SC_PAGESIZE);if(page0<=0)return {};
    size_t page=size_t(page0);
    if(blocks>(std::numeric_limits<size_t>::max()-page+1)/66)return {};
    size_t bytes=((blocks*66+page-1)/page)*page;
    std::lock_guard<std::mutex> lock(mu_);
    Entry* entry=&entries_[size_t(key)];reap(*entry);
    if(entry->retired)return {};
    entry->stamp=++clock_;if(entry->hits<std::numeric_limits<unsigned>::max())++entry->hits;
    if(entry->value){for(int i=0;i<3;++i){auto m=entry->value->matrix(i);if(m.n!=shape[i].n||m.rows!=shape[i].rows)return {};}
        return entry->value;}
    if(entry->hits<min_hits_||bytes>budget_||used_>budget_)return {};
    while(bytes>budget_-used_){Entry* old=nullptr;
        for(auto& e:entries_)if(&e!=entry&&e.value&&e.value.use_count()==1&&
            (!old||e.retired||(!old->retired&&e.stamp<old->stamp)))old=&e;
        if(!old)return {};
        clear(*old);
    }
    try{
        auto x=std::shared_ptr<Expert>(new Expert);
        void* p=mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        if(p==MAP_FAILED)return {};
        x->base_=p;x->mapped_=bytes;x->blocks_=blocks;
#ifdef MADV_HUGEPAGE
        (void)madvise(p,bytes,MADV_HUGEPAGE);
#endif
        auto* q=static_cast<Block*>(p);auto* s=reinterpret_cast<uint16_t*>(q+blocks);
        for(size_t i=0;i<blocks;++i){::new(static_cast<void*>(q+i)) Block;::new(static_cast<void*>(s+i)) uint16_t;}
        for(int i=0;i<3;++i){x->shape_[i]=shape[i];x->offsets_[i]=offsets[i];
            if(!build(ctx,i,q+offsets[i],s+offsets[i],shape[i]))return {};}
        if(mprotect(p,bytes,PROT_READ)!=0)return {};
        used_+=bytes;entry->value=x;return x;
    }catch(...){return {};}
#else
    (void)key;(void)shape;(void)build;(void)ctx;return {};
#endif
}
}
