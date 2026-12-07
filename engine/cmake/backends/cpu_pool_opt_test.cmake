# CPU native-expert-only deterministic tests for the P2 pool optimizations.
add_executable(cpu_pool_opt_test "${CMAKE_CURRENT_LIST_DIR}/../../tests/cpu/cpu_pool_opt_test.cpp")
target_compile_features(cpu_pool_opt_test PRIVATE cxx_std_20)
target_link_libraries(cpu_pool_opt_test PRIVATE strata_kernels_cpu)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(cpu_pool_opt_test PRIVATE -Wall -Wextra -Werror -UNDEBUG)
endif()
add_test(NAME cpu_pool_opt_test COMMAND cpu_pool_opt_test)
set_tests_properties(cpu_pool_opt_test PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77)
