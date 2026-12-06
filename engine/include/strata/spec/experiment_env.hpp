#pragma once
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
namespace strata::spec::experiment_env {
inline bool on(const char* key) {const char* s=std::getenv(key);return s&&std::strcmp(s,"1")==0;}
inline int integer(const char* key,int fallback,int lo,int hi) {
    const char* s=std::getenv(key);if(!s||!*s)return fallback;
    char* end=nullptr;errno=0;long v=std::strtol(s,&end,10);
    return !errno&&end!=s&&!*end&&v>=lo&&v<=hi?static_cast<int>(v):fallback;
}
inline double real(const char* key,double fallback,double lo,double hi) {
    const char* s=std::getenv(key);if(!s||!*s)return fallback;
    char* end=nullptr;errno=0;double v=std::strtod(s,&end);
    return !errno&&end!=s&&!*end&&std::isfinite(v)&&v>=lo&&v<=hi?v:fallback;
}
}
