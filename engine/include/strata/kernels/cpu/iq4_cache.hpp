#pragma once
#include "vnni_iq4.hpp"
#include <memory>
#include <mutex>
#include <vector>
namespace strata::kernels::cpu::iq4 {
// A Cache belongs to ONE immutable model source/epoch. Never key by a staging
// buffer address. Destroy/recreate on model reload. All calls are CPU-side.
struct Shape { int n, rows; };
struct Expert {
    ~Expert();
    Expert(const Expert&)=delete; Expert& operator=(const Expert&)=delete;
    Matrix matrix(int role) const noexcept;
    size_t bytes() const noexcept { return mapped_; }
private:
    friend class Cache;
    Expert()=default;
    void* base_=nullptr; size_t mapped_=0;
    Shape shape_[3]{}; size_t offsets_[3]{}, blocks_=0;
};
class Cache {
public:
    using Lease=std::shared_ptr<const Expert>;
    // Builder writes the complete owned copy synchronously. No input pointer
    // is retained. All three matrices share one SoA mapping, then mprotect RO.
    using Build=bool (*)(void*,int,Block*,uint16_t*,Shape);
    explicit Cache(size_t budget=0, size_t slots=4096, unsigned min_hits=3);
    static size_t env_budget() noexcept;
    static unsigned env_min_hits() noexcept;
    bool enabled() const noexcept { return !entries_.empty(); }
    // Dense key = layer * n_expert + expert; lookup counts a CPU hit,
    // a miss is counted only by acquire after the original blob is ready.
    Lease lookup(uint64_t key);
    // Called once per distinct CPU expert evaluation, not per row task.
    Lease acquire(uint64_t key,const Shape (&shape)[3],Build,void*);
    // Call on VRAM promotion; an active lease remains safe and charged until
    // it drains. No new lease is issued for a retired mapping.
    void retire(uint64_t key);
    void retire_resident(uint64_t first,const int32_t* resident,size_t n);
    size_t charged() const;
private:
    struct Entry { uint64_t stamp=0; unsigned hits=0; bool retired=false; Lease value; };
    void clear(Entry&);
    void retire_locked(Entry&);
    void reap(Entry&);
    mutable std::mutex mu_;
    std::vector<Entry> entries_;
    size_t budget_=0, used_=0;
    uint64_t clock_=0; unsigned min_hits_=3;
};
}
