#include "strata/spec/adaptive_window.hpp"
#include "strata/spec/fuzzy_verify.hpp"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <iostream>
using namespace strata::spec;
static AdaptiveRound round(int k,int accepted,double ms,uint64_t bytes=0) {
    AdaptiveRound r; r.width=k;r.neural_offered=k-1;r.neural_exact=accepted;r.committed=accepted+1;
    r.ms=ms;r.miss_bytes=bytes;r.misses=bytes?100:0;r.expert_entries=100;r.expert_union=50;r.pure_neural=r.complete=true;return r;
}
int main(){
    assert(!AdaptiveConfig{}.sync_timing);
    assert(adaptive_config_from_env().sync_timing ==
           (experiment_env::on("STRATA_ADAPT_SPEC") && experiment_env::on("STRATA_ADAPT_SPEC_SYNC_TIMING")));
    AdaptiveConfig c;c.enabled=true;c.explore_every=8;c.cooldown=5;c.probe_rounds=4;
    AdaptiveWindow a(c,6);for(int i=0;i<80;++i){int k=a.width(6);a.observe(round(k,k-1,10));}assert(a.width(6)==6);assert(a.stats(6).tps==600);assert(a.stats(6).reuse==.5);
    for(int i=0;i<8;++i){int k=a.width(6);a.observe(round(k,0,80,256ull<<20));}assert(a.width(6)==2);
    for(int i=0;i<100;++i){auto r=round(2,1,1);r.pure_neural=false;r.suffix_accepted=5;r.neural_exact=0;r.committed=6;a.observe(r);}assert(a.width(6)==2&&a.stats(2).n==0&&a.recent_counts().suffix==320);
    AdaptiveWindow cold(c,6);for(int i=0;i<80;++i){int k=cold.width(6);cold.observe(round(k,k-1,10));}assert(cold.width(6)==6);for(int i=0;i<2;++i)cold.observe(round(6,5,100,512ull<<20));assert(cold.width(6)==4);
    AdaptiveWindow mixed(c,6,4,true);auto fr=round(4,1,10);fr.fuzzy_policy_active=true;fr.neural_fuzzy=1;fr.committed=3;mixed.observe(fr);assert(mixed.stats(4).exact==1&&mixed.stats(4).fuzzy==1&&mixed.stats(4).committed==3);
    AdaptiveWindow h(c,6);for(int i=0;i<8;++i)h.observe(round(4,3,10));assert(h.width(6)==6);for(int i=0;i<4;++i)h.observe(round(6,5,14.9));assert(h.width(6)==4);for(int i=0;i<5;++i){h.observe(round(4,3,10));assert(h.width(6)==4);}
    AdaptiveWindow capped(c,5);assert(capped.width(5)==4);capped.reduce_cap(3);assert(capped.width(6)==3);AdaptiveWindow off({},6);assert(off.width(6)==6);
    std::vector<std::string> words={"hello"," world","42","(","+","  word","\n","return","while","'",";","there","other","<eos>","中文","\tword","also"};
    FuzzyGuard g(words);assert(g.safe(0)&&g.safe(1)&&g.safe(11));for(int i:{2,3,4,5,6,7,8,9,10,13,15})assert(!g.safe(i));
    assert(g.safe(14)&&!g.safe(14,false));
    for(const auto* p:{"（","）","【","】","｛","｝","；","：","中文1","中文\n","中文＋","１２"}) assert(!fuzzy_piece_kind(p));
    assert(!fuzzy_piece_kind("\xF0\x84\xB8\x80")); // overlong UTF-8 for U+4e00
    for(const auto* p:{"不","非","无","未","没","否"," 不"," 否","not","no","never","true","false","null","none","nil"," NO","Never","TRUE"})
        assert(!fuzzy_piece_kind(p));
    FuzzyGuard logic({"不","世界","never","hello","no","FALSE"});
    FuzzyConfig logic_cfg; logic_cfg.enabled=true;
    const float logic_logits[]={.9f,1,.8f,.7f,.6f,.5f};
    assert(judge(logic_cfg,logic,0,1,logic_logits,6)==Verdict::reject);
    assert(judge(logic_cfg,logic,2,1,logic_logits,6)==Verdict::reject);
    const float protected_target_logits[]={1,.9f,.8f,.7f,.6f,.5f};
    assert(judge(logic_cfg,logic,1,0,protected_target_logits,6)==Verdict::reject);
    assert(judge(logic_cfg,logic,0,0,nullptr,0)==Verdict::exact);
    FuzzyGuard chinese({"中文","汉语","世界","这里","自然","（）"});
    FuzzyConfig chinese_cfg; chinese_cfg.enabled=true;
    const float chinese_logits[]={1,.9f,.8f,.7f,.4f,-10};
    assert(judge(chinese_cfg,chinese,1,0,chinese_logits,6)==Verdict::fuzzy);
    chinese_cfg.allow_cjk=false;
    assert(judge(chinese_cfg,chinese,1,0,chinese_logits,6)==Verdict::reject);
    chinese.force_exact(1); assert(!chinese.safe(1));

    // Loader rejects a wrong identity, length, flag, truncated or trailing payload.
    const char* guard_path="adaptive_fuzzy_guard_test.bin";
    std::array<uint8_t,47> fixture{};
    std::memcpy(fixture.data(),"STFUZ002",8); fixture[8]=3;
    for(size_t i=12;i<44;++i) fixture[i]=0xaa;
    fixture[44]=1; fixture[45]=2;
    auto write_guard=[&](size_t n,bool trailing=false) {
        auto* fp=std::fopen(guard_path,"wb"); assert(fp);
        assert(std::fwrite(fixture.data(),1,n,fp)==n);
        if(trailing) assert(std::fputc(0,fp)!=EOF);
        assert(std::fclose(fp)==0);
    };
    FuzzyGuard loaded; const std::string expected(64,'a');
    write_guard(fixture.size());
    assert(loaded.load(guard_path,3,expected.c_str())&&loaded.safe(0)&&loaded.safe(1)&&!loaded.safe(2));
    assert(!loaded.load(guard_path,4)&&loaded.size()==0);
    assert(!loaded.load(guard_path,3,"wrong")&&loaded.size()==0);
    write_guard(fixture.size()-1); assert(!loaded.load(guard_path,3));
    write_guard(fixture.size(),true); assert(!loaded.load(guard_path,3));
    fixture[7]='1';write_guard(fixture.size());assert(!loaded.load(guard_path,3)); // reject stale policy
    fixture[7]='2';
    fixture[46]=3;write_guard(fixture.size());assert(!loaded.load(guard_path,3));
    fixture[0]=0;write_guard(fixture.size());assert(!loaded.load(guard_path,3));
    assert(std::remove(guard_path)==0);
    FuzzyConfig f;std::vector<float> l(words.size(),-10);l[0]=1;l[1]=.8f;l[11]=.7f;l[12]=.6f;l[16]=.5f;
    for(int d=0;d<(int)words.size();++d)for(int t=0;t<(int)words.size();++t)assert(judge(f,g,d,t,nullptr,0)==(d==t?Verdict::exact:Verdict::reject));
    f.enabled=true;assert(judge(f,g,1,0,l.data(),l.size())==Verdict::fuzzy);assert(judge(f,g,16,0,l.data(),l.size())==Verdict::reject);
    auto x=l;x[1]=.5f;assert(judge(f,g,1,0,x.data(),x.size())==Verdict::reject);x=l;x[2]=.9f;assert(judge(f,g,2,0,x.data(),x.size())==Verdict::reject);
    x.assign(words.size(),-20);x[0]=1;x[1]=.8f;f.confidence=.5;assert(judge(f,g,1,0,x.data(),x.size())==Verdict::reject);f.confidence=.85;
    x.assign(words.size(),-20);x[0]=1;x[1]=-2;f.delta=4;assert(judge(f,g,1,0,x.data(),x.size())==Verdict::reject);f.delta=.35;
    x=l;x[3]=2;assert(judge(f,g,1,0,x.data(),x.size())==Verdict::reject);x=l;x[3]=NAN;assert(judge(f,g,1,0,x.data(),x.size())==Verdict::reject);
    x=l;x[14]=.9f;assert(judge(f,g,14,0,x.data(),x.size())==Verdict::fuzzy);f.allow_cjk=false;assert(judge(f,g,14,0,x.data(),x.size())==Verdict::reject);f.allow_cjk=true;
    AcceptanceCounts count;count.add(judge(f,g,0,0,nullptr,0));count.add(judge(f,g,1,0,l.data(),l.size()));count.add(judge(f,g,2,0,l.data(),l.size()));assert(count.exact_accepted_tokens==1&&count.fuzzy_accepted_tokens==1);
    std::cout<<"adaptive + fuzzy deterministic tests passed\n";
}
