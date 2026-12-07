#include "strata/core/fetch_window_diag.hpp"
#include <cassert>
#include <cstdio>
#include <string>
using strata::core::FetchWindowDiag;
int main() {
    FetchWindowDiag d;
    d.begin(7); d.admitted=2; d.fetch_skipped_unsafe_overwrite=3;
    std::FILE* f=std::tmpfile(); assert(f);
    d.emit(f); std::rewind(f);
    char b[512]{};
    if (FetchWindowDiag::enabled()) {
        assert(std::fgets(b,sizeof b,f));
        assert(std::string(b).find("fetch_skipped_unsafe_overwrite=3")!=std::string::npos);
    } else assert(!std::fgets(b,sizeof b,f));
    std::fclose(f);
    d.begin(8); assert(d.epoch==8 && !d.admitted && !d.fetch_skipped_unsafe_overwrite);
    std::puts("fetch_window_diag_test: PASS");
}
