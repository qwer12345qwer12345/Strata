#pragma once
#include "strata/spec/experiment_env.hpp"
#include <cmath>
#include <cstdio>
#include <array>
#include <cstring>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace strata::spec {
struct FuzzyConfig { bool enabled=false; bool allow_cjk=true; int top_k=4; double delta=.35, confidence=.85; };
inline FuzzyConfig fuzzy_config_from_env() {
    using namespace experiment_env;
    FuzzyConfig c; c.enabled=on("STRATA_FUZZY_VERIFY");
    if(c.enabled) {
        c.allow_cjk=integer("STRATA_FUZZY_ALLOW_CJK",1,0,1)!=0;
        c.top_k=integer("STRATA_FUZZY_TOP_K",4,1,64);
        c.delta=real("STRATA_FUZZY_DELTA_LOGIT",.35,0,10);
        c.confidence=real("STRATA_FUZZY_CONFIDENCE",.85,.01,1);
    }
    return c;
}
// 1 = ASCII word, 2 = CJK word. All other Unicode and malformed UTF-8 fail closed.
inline uint8_t fuzzy_piece_kind(std::string_view piece) {
    if(!piece.empty() && piece.front()==' ') piece.remove_prefix(1);
    if(piece.empty()) return false;
    bool han=true;
    for(size_t i=0;i<piece.size();) {
        const unsigned char b=static_cast<unsigned char>(piece[i++]);
        uint32_t cp=b; int more=0;
        if(b>=0xe0&&b<=0xef) {cp=b&15;more=2;}
        else if(b>=0xf0&&b<=0xf4) {cp=b&7;more=3;}
        else {han=false;break;}
        if(i+static_cast<size_t>(more)>piece.size()) {han=false;break;}
        for(int j=0;j<more;++j) {
            const unsigned char v=static_cast<unsigned char>(piece[i++]);
            if((v&0xc0)!=0x80) {han=false;break;}
            cp=(cp<<6)|(v&63);
        }
        if(!han || (more==3&&cp<0x10000) || !((cp>=0x3400&&cp<=0x4dbf)||(cp>=0x4e00&&cp<=0x9fff)||
                      (cp>=0x20000&&cp<=0x2ebef)||(cp>=0x30000&&cp<=0x323af))) {han=false;break;}
    }
    if(han) {
        constexpr std::array<std::string_view,6> logical={"不","非","无","未","没","否"};
        for(const auto word:logical) if(piece==word) return 0;
        return 2;
    }
    std::string word;
    for(unsigned char c:piece) {
        if(c>='A'&&c<='Z') c=static_cast<unsigned char>(c-'A'+'a');
        if(c<'a'||c>'z') return false;
        word.push_back(static_cast<char>(c));
    }
    constexpr std::string_view keywords=" if else elif for while do switch case default break continue return yield def class struct enum union typedef using namespace template typename public private protected static const constexpr consteval volatile mutable auto int float double char bool void long short signed unsigned true false null nullptr none import from as try catch except finally throw raise with async await match lambda pass in is not no never and or new delete operator sizeof typeof let var function export extends implements interface package module require include define endif ifdef ifndef elif pragma assert goto super self this select insert update drop where join on create table begin end then declare grant revoke commit rollback print fn mut pub impl trait unsafe move ref loop dyn crate use mod extern type guard defer protocol extension nil var val fun object when out override final sealed open internal global nonlocal del except synchronized transient native strictfp abstract instanceof throws boolean byte record number string of ";
    return keywords.find(" "+word+" ")==std::string_view::npos ? 1 : 0;
}
class FuzzyGuard {
    std::vector<uint8_t> safe_;
public:
    FuzzyGuard()=default;
    // File: 8-byte magic, LE uint32 size, SHA256 of tokenizer.json, then one byte per ID.
    // Optional expected fingerprint pins the tokenizer identity; size alone cannot prove ID identity.
    bool load(const char* path,size_t vocab,const char* expected=nullptr) {
        safe_.clear();
        if(!path||!*path||vocab==0||vocab>0xffffffffu) return false;
        std::FILE* f=std::fopen(path,"rb"); if(!f) return false;
        std::array<uint8_t,44> h{};
        bool ok=std::fread(h.data(),1,h.size(),f)==h.size()&&std::memcmp(h.data(),"STFUZ002",8)==0;
        uint32_t n=0; for(unsigned i=0;i<4;++i)n|=uint32_t(h[8+i])<<(8*i);
        bool nonzero=false; for(size_t i=12;i<h.size();++i) nonzero=nonzero||h[i]!=0;
        ok=ok&&n==vocab&&nonzero;
        if(ok&&expected) {
            const char* hex="0123456789abcdef"; std::string got;
            for(size_t i=12;i<h.size();++i) {got+=hex[h[i]>>4];got+=hex[h[i]&15];}
            ok=got==expected;
        }
        if(ok) {
            safe_.resize(vocab);
            ok=std::fread(safe_.data(),1,vocab,f)==vocab&&std::fgetc(f)==EOF&&!std::ferror(f);
            for(uint8_t b:safe_) if(b>2) ok=false;
        }
        std::fclose(f); if(!ok) safe_.clear(); return ok;
    }
    explicit FuzzyGuard(const std::vector<std::string>& decoded, const std::vector<uint8_t>& special={}) {
        safe_.resize(decoded.size());
        if(!special.empty()&&special.size()!=decoded.size()) return;
        for(size_t i=0;i<decoded.size();++i) safe_[i]=(special.empty()||!special[i]) ? fuzzy_piece_kind(decoded[i]) : 0;
    }
    void force_exact(int64_t id) { if(id>=0&&static_cast<uint64_t>(id)<safe_.size()) safe_[static_cast<size_t>(id)]=0; }
    bool safe(int id,bool allow_cjk=true) const {return id>=0 && static_cast<size_t>(id)<safe_.size() && (safe_[id]==1||(allow_cjk&&safe_[id]==2));}
    size_t size() const {return safe_.size();}
};
enum class Verdict {reject,exact,fuzzy};
inline Verdict judge(const FuzzyConfig& c,const FuzzyGuard& g,int draft,int target,const float* logits,size_t n) {
    if(draft==target) return Verdict::exact; // old acceptance predicate, no logits access
    if(!c.enabled||!logits||n!=g.size()||!g.safe(draft,c.allow_cjk)||!g.safe(target,c.allow_cjk)||c.top_k<1||
       !std::isfinite(c.delta)||c.delta<0||!std::isfinite(c.confidence)||c.confidence<=0||c.confidence>1) return Verdict::reject;
    const double best=logits[target], candidate=logits[draft];
    if(!std::isfinite(best)||!std::isfinite(candidate)||best<candidate||best-candidate>c.delta) return Verdict::reject;
    int rank=1; double denom=0;
    for(size_t i=0;i<n;++i) {
        const double v=logits[i];
        if(!std::isfinite(v)||v>best) return Verdict::reject; // fail closed on stale logits/non-greedy target
        if(v>candidate||(v==candidate&&i<static_cast<size_t>(draft))) ++rank;
        denom+=std::exp(v-best);
    }
    if(rank>c.top_k||1.0/denom>=c.confidence) return Verdict::reject;
    return Verdict::fuzzy;
}
struct AcceptanceCounts {uint64_t exact_accepted_tokens=0,fuzzy_accepted_tokens=0; void add(Verdict v) {if(v==Verdict::exact)++exact_accepted_tokens;else if(v==Verdict::fuzzy)++fuzzy_accepted_tokens;}};
} // namespace strata::spec
