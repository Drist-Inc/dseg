cmake_minimum_required(VERSION 3.21)
project(dseg VERSION 1.0.0 LANGUAGES CXX)

include(cmake/ReproducibleBuild.cmake)
include(CheckCXXSourceCompiles)
include(CMakePushCheckState)

option(DSEG_BUILD_TESTS "Build SIMD validation tests" ${PROJECT_IS_TOP_LEVEL})
option(DSEG_BUILD_BENCH "Build the CPU benchmark" ${PROJECT_IS_TOP_LEVEL})
option(DSEG_ENABLE_TEST_HOOKS "Expose process-wide backend overrides" OFF)
option(DSEG_ENABLE_SANITIZERS "Instrument with ASan and UBSan" OFF)
option(DSEG_ENABLE_TSAN "Instrument with TSan" OFF)
option(DSEG_REQUIRE_Z3 "Require the Python Z3 bindings" OFF)

file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/model_version" _model_hash LIMIT_COUNT 1)
set(DSEG_MODEL_FILE "" CACHE FILEPATH "Local .dseg file for tests and benchmarks")
set(DSEG_MODEL_URL "" CACHE STRING "Optional URL of a raw .dseg file")
set(DSEG_MODEL_SHA256 "${_model_hash}" CACHE STRING "Expected SHA-256 for the model")
if(DSEG_MODEL_FILE)
    file(SHA256 "${DSEG_MODEL_FILE}" _actual)
    if(NOT _actual STREQUAL DSEG_MODEL_SHA256)
        message(FATAL_ERROR "Model SHA-256 mismatch for ${DSEG_MODEL_FILE}, got ${_actual}")
    endif()
elseif(DSEG_MODEL_URL)
    set(DSEG_MODEL_FILE "${CMAKE_CURRENT_BINARY_DIR}/portrait_pp_humansegv2_lite.dseg")
    file(DOWNLOAD "${DSEG_MODEL_URL}" "${DSEG_MODEL_FILE}"
         EXPECTED_HASH "SHA256=${DSEG_MODEL_SHA256}" TLS_VERIFY ON)
endif()

set(_baseline src/segmenter.cpp src/compositor.cpp src/effects_simd.cpp)
add_library(dseg STATIC ${_baseline})
add_library(dseg::dseg ALIAS dseg)
target_compile_features(dseg PUBLIC cxx_std_23)
target_include_directories(dseg PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
                                       "$<INSTALL_INTERFACE:include>")
set_target_properties(dseg PROPERTIES POSITION_INDEPENDENT_CODE ON
    INTERPROCEDURAL_OPTIMIZATION OFF UNITY_BUILD OFF CXX_EXTENSIONS OFF)

# Preserve finite checks when embedded in a project that enables fast math.
if(MSVC)
    target_compile_options(dseg PRIVATE /fp:precise)
else()
    target_compile_options(dseg PRIVATE -fno-fast-math)
endif()

if(DSEG_BUILD_TESTS OR DSEG_BUILD_BENCH OR DSEG_ENABLE_TEST_HOOKS)
    target_compile_definitions(dseg PUBLIC DSEG_ENABLE_TEST_HOOKS=1)
endif()

string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _arch)
if(APPLE AND CMAKE_OSX_ARCHITECTURES)
    string(TOLOWER "${CMAKE_OSX_ARCHITECTURES}" _arch)
endif()
if(EMSCRIPTEN)
    target_compile_options(dseg PRIVATE -msimd128)
elseif(_arch MATCHES "^(x86_64|amd64)$" AND NOT CMAKE_OSX_ARCHITECTURES MATCHES "arm64"
       AND NOT ANDROID_ABI MATCHES "^arm")
    set(_arch x86_64)
    set(_dseg_have_avx512 FALSE)
    set(_dseg_have_avx512_vnni FALSE)
    target_sources(dseg PRIVATE src/effects_simd_avx2.cpp)
    target_compile_definitions(dseg PRIVATE DSEG_X86_RTCD=1)
    if(MSVC)
        set_source_files_properties(src/effects_simd_avx2.cpp PROPERTIES COMPILE_OPTIONS /arch:AVX2)
    else()
        set(_exclude_common -mno-avxvnni -mno-bmi -mno-bmi2 -mno-popcnt -mno-lzcnt
                            -mno-aes -mno-pclmul -mno-f16c -fno-lto)
        set(_exclude -mno-avx512f -mno-avx512vnni ${_exclude_common})
        set_source_files_properties(${_baseline} PROPERTIES COMPILE_OPTIONS
            "-march=x86-64;-mno-sse3;-mno-ssse3;-mno-sse4.1;-mno-sse4.2;-mno-avx;-mno-avx2;-mno-fma;${_exclude}")
        set_source_files_properties(src/effects_simd_avx2.cpp PROPERTIES COMPILE_OPTIONS
            "-march=x86-64;-mavx2;-mfma;-mvzeroupper;${_exclude}")

        cmake_push_check_state(RESET)
        set(CMAKE_REQUIRED_FLAGS "-march=x86-64 -mavx2 -mfma -mavx512f -mavx512vl -mno-avxvnni -mno-bmi -mno-bmi2 -mno-popcnt")
        check_cxx_source_compiles("
            #include <immintrin.h>
            #if !defined(__AVX2__) || !defined(__FMA__) || !defined(__AVX512F__) || !defined(__AVX512VL__)
            #error missing AVX-512F+VL
            #endif
            __m512 f(__m512 a, __m512 b, __m512 c) { return _mm512_fmadd_ps(a, b, c); }
            int main() { return 0; }
        " DSEG_CXX_HAS_AVX512)
        cmake_pop_check_state()
        if(DSEG_CXX_HAS_AVX512)
            target_sources(dseg PRIVATE src/effects_simd_avx512.cpp)
            target_compile_definitions(dseg PRIVATE DSEG_HAVE_AVX512=1)
            set_source_files_properties(src/effects_simd_avx512.cpp PROPERTIES COMPILE_OPTIONS
                "-march=x86-64;-mavx2;-mfma;-mavx512f;-mavx512vl;-mno-avx512bw;-mno-avx512dq;-mno-avx512vnni;-mvzeroupper;-mno-avxvnni;-mno-bmi;-mno-bmi2;-mno-popcnt;-mno-lzcnt;-mno-aes;-mno-pclmul;-fno-lto")
            set(_dseg_have_avx512 TRUE)

            cmake_push_check_state(RESET)
            set(CMAKE_REQUIRED_FLAGS "-march=x86-64 -mavx2 -mfma -mavx512f -mavx512vl -mavx512vnni -mno-avx512bw -mno-avx512dq -mno-avxvnni -mno-bmi -mno-bmi2 -mno-popcnt")
            check_cxx_source_compiles("
                #include <immintrin.h>
                #if !defined(__AVX2__) || !defined(__FMA__) || !defined(__AVX512F__) || !defined(__AVX512VL__) || !defined(__AVX512VNNI__)
                #error missing AVX-512-VNNI
                #endif
                __m512i f(__m512i a, __m512i b, __m512i c) { return _mm512_dpbusd_epi32(a, b, c); }
                int main() { return 0; }
            " DSEG_CXX_HAS_AVX512_VNNI)
            cmake_pop_check_state()
            if(DSEG_CXX_HAS_AVX512_VNNI)
                target_sources(dseg PRIVATE src/effects_simd_avx512_vnni.cpp)
                target_compile_definitions(dseg PRIVATE DSEG_HAVE_AVX512_VNNI=1)
                set_source_files_properties(src/effects_simd_avx512_vnni.cpp PROPERTIES COMPILE_OPTIONS
                    "-march=x86-64;-mavx2;-mfma;-mavx512f;-mavx512vl;-mavx512vnni;-mno-avx512bw;-mno-avx512dq;-mvzeroupper;-mno-avxvnni;-mno-bmi;-mno-bmi2;-mno-popcnt;-mno-lzcnt;-mno-aes;-mno-pclmul;-fno-lto")
                set(_dseg_have_avx512_vnni TRUE)
            endif()
        endif()
    endif()
elseif(_arch MATCHES "^(arm64|aarch64)$" OR ANDROID_ABI STREQUAL "arm64-v8a")
    set(_arch aarch64)
    if((APPLE OR CMAKE_SYSTEM_NAME STREQUAL "Linux" OR ANDROID) AND NOT MSVC)
        # Enable only the extension checked at runtime, even with a native CPU or LTO in the parent.
        set_source_files_properties(${_baseline} PROPERTIES COMPILE_OPTIONS "-mcpu=generic;-march=armv8-a;-fno-lto")
        cmake_push_check_state(RESET)
        set(CMAKE_REQUIRED_FLAGS "-mcpu=generic -march=armv8-a+dotprod -fno-lto")
        check_cxx_source_compiles("
            #include <arm_neon.h>
            int32x4_t f(int32x4_t a, int8x16_t b, int8x16_t c) { return vdotq_s32(a, b, c); }
            int main() { return 0; }
        " DSEG_CXX_HAS_DOTPROD)
        cmake_pop_check_state()
        if(DSEG_CXX_HAS_DOTPROD)
            target_sources(dseg PRIVATE src/effects_simd_dotprod.cpp)
            target_compile_definitions(dseg PRIVATE DSEG_HAVE_DOTPROD=1)
            set_source_files_properties(src/effects_simd_dotprod.cpp PROPERTIES
                COMPILE_OPTIONS "-mcpu=generic;-march=armv8-a+dotprod;-fno-lto")
        endif()
    endif()
endif()

if(DSEG_ENABLE_SANITIZERS AND DSEG_ENABLE_TSAN)
    message(FATAL_ERROR "Choose either ASan+UBSan or TSan")
endif()
if(DSEG_ENABLE_SANITIZERS OR DSEG_ENABLE_TSAN)
    if(MSVC)
        message(FATAL_ERROR "Sanitizers require GCC or Clang")
    endif()
    if(DSEG_ENABLE_TSAN)
        set(_san -fsanitize=thread)
    else()
        set(_san -fsanitize=address,undefined -fno-sanitize-recover=all)
    endif()
    target_compile_options(dseg PUBLIC ${_san} -fno-omit-frame-pointer)
    target_link_options(dseg PUBLIC ${_san})
endif()

function(dseg_executable name)
    add_executable(${name} tests/${name}.cpp)
    target_link_libraries(${name} PRIVATE dseg::dseg)
    if(DSEG_MODEL_FILE)
        target_compile_definitions(${name} PRIVATE DSEG_MODEL_FILE="${DSEG_MODEL_FILE}")
    endif()
endfunction()

if(DSEG_BUILD_TESTS OR DSEG_REQUIRE_Z3)
    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_FOUND)
        execute_process(COMMAND "${Python3_EXECUTABLE}" -c "import z3"
            RESULT_VARIABLE _z3_rc OUTPUT_QUIET ERROR_QUIET)
    endif()
    if(DSEG_REQUIRE_Z3 AND NOT _z3_rc STREQUAL "0")
        message(FATAL_ERROR "DSEG_REQUIRE_Z3 requires Python 3 and z3-solver")
    endif()
endif()

if(DSEG_BUILD_TESTS)
    enable_testing()
    find_package(Threads REQUIRED)
    set(_tests rtcd diff_simd)
    if(UNIX AND NOT EMSCRIPTEN)
        list(APPEND _tests guard_pages)
    endif()
    foreach(test IN LISTS _tests)
        dseg_executable(test_${test})
        target_link_libraries(test_${test} PRIVATE Threads::Threads)
        add_test(NAME dseg_${test} COMMAND test_${test})
    endforeach()
    if(UNIX AND (_arch STREQUAL "aarch64" OR (NOT APPLE AND _arch STREQUAL "x86_64")) AND
       NOT DSEG_ENABLE_SANITIZERS AND NOT DSEG_ENABLE_TSAN)
        find_program(DSEG_OBJDUMP NAMES objdump llvm-objdump)
        if(Python3_FOUND AND DSEG_OBJDUMP)
            set(_isa_cmd "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_isa.py" --arch "${_arch}"
                --objdump "${DSEG_OBJDUMP}" --archive $<TARGET_FILE:dseg>
                --dispatch-source "${CMAKE_CURRENT_SOURCE_DIR}/src/effects_simd.cpp")
            if(_dseg_have_avx512)
                list(APPEND _isa_cmd --expect-avx512)
            endif()
            if(_dseg_have_avx512_vnni)
                list(APPEND _isa_cmd --expect-avx512-vnni)
            endif()
            if(_arch STREQUAL "aarch64" AND DSEG_CXX_HAS_DOTPROD)
                list(APPEND _isa_cmd --expect-dotprod)
            endif()
            add_test(NAME dseg_isa_check COMMAND ${_isa_cmd})
        else()
            message(WARNING "ISA checks require Python and objdump")
        endif()
    endif()
    if(_z3_rc STREQUAL "0")
        set(_z3_cmd "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify_simd_z3.py")
        if(DSEG_OBJDUMP AND NOT DSEG_ENABLE_SANITIZERS AND NOT DSEG_ENABLE_TSAN)
            list(APPEND _z3_cmd --objdump "${DSEG_OBJDUMP}" --archive $<TARGET_FILE:dseg>)
        endif()
        add_test(NAME dseg_z3_simd COMMAND ${_z3_cmd})
    endif()
endif()

if(DSEG_BUILD_BENCH)
    dseg_executable(bench_dseg)
    if(DSEG_BUILD_TESTS AND NOT DSEG_ENABLE_SANITIZERS AND NOT DSEG_ENABLE_TSAN)
        add_test(NAME dseg_bench COMMAND bench_dseg)
    endif()
endif()
