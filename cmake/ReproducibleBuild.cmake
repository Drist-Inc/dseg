# Deterministic / reproducible build flags so identical source commits built
# with the same preset and toolchain produce bit-for-bit identical binaries,
# static archives, and packages regardless of build directory or clock.

get_property(_repro_done GLOBAL PROPERTY DRISCORD_REPRODUCIBLE_BUILD_CONFIGURED)
if(_repro_done)
    unset(_repro_done)
    return()
endif()
unset(_repro_done)

set(_repro_default ON)
if(DEFINED DRISCORD_REPRODUCIBLE_BUILD AND NOT DRISCORD_REPRODUCIBLE_BUILD)
    set(_repro_default OFF)
endif()

option(REPRODUCIBLE_BUILD
    "Enable deterministic/reproducible build flags" ${_repro_default})
unset(_repro_default)

if(DEFINED DRISCORD_REPRODUCIBLE_BUILD AND NOT DRISCORD_REPRODUCIBLE_BUILD)
    return()
endif()
if(NOT REPRODUCIBLE_BUILD)
    return()
endif()

set_property(GLOBAL PROPERTY DRISCORD_REPRODUCIBLE_BUILD_CONFIGURED TRUE)

include(CheckCXXCompilerFlag)
include(CheckLinkerFlag)

# Probe compiler flags without requiring a full link step (important for
# cross-compilation and Emscripten toolchains).
set(_repro_saved_try_compile_type "${CMAKE_TRY_COMPILE_TARGET_TYPE}")
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)

file(REAL_PATH "${CMAKE_SOURCE_DIR}" _repro_real_source_dir)
file(REAL_PATH "${CMAKE_BINARY_DIR}" _repro_real_binary_dir)

if(MSVC)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        # clang-cl + lld-link
        check_cxx_compiler_flag("-ffile-prefix-map=/a=/b" REPRO_HAS_FILE_PREFIX_MAP)
        if(REPRO_HAS_FILE_PREFIX_MAP)
            add_compile_options(
                "-ffile-prefix-map=${CMAKE_SOURCE_DIR}=/src"
                "-ffile-prefix-map=${CMAKE_BINARY_DIR}=/build")
            if(NOT _repro_real_source_dir STREQUAL CMAKE_SOURCE_DIR)
                add_compile_options("-ffile-prefix-map=${_repro_real_source_dir}=/src")
            endif()
            if(NOT _repro_real_binary_dir STREQUAL CMAKE_BINARY_DIR)
                add_compile_options("-ffile-prefix-map=${_repro_real_binary_dir}=/build")
            endif()
        else()
            check_cxx_compiler_flag("-fmacro-prefix-map=/a=/b" REPRO_HAS_MACRO_PREFIX_MAP)
            if(REPRO_HAS_MACRO_PREFIX_MAP)
                add_compile_options(
                    "-fmacro-prefix-map=${CMAKE_SOURCE_DIR}=/src"
                    "-fmacro-prefix-map=${CMAKE_BINARY_DIR}=/build")
                if(NOT _repro_real_source_dir STREQUAL CMAKE_SOURCE_DIR)
                    add_compile_options("-fmacro-prefix-map=${_repro_real_source_dir}=/src")
                endif()
                if(NOT _repro_real_binary_dir STREQUAL CMAKE_BINARY_DIR)
                    add_compile_options("-fmacro-prefix-map=${_repro_real_binary_dir}=/build")
                endif()
            endif()
            check_cxx_compiler_flag("-fdebug-prefix-map=/a=/b" REPRO_HAS_DEBUG_PREFIX_MAP)
            if(REPRO_HAS_DEBUG_PREFIX_MAP)
                add_compile_options(
                    "-fdebug-prefix-map=${CMAKE_SOURCE_DIR}=/src"
                    "-fdebug-prefix-map=${CMAKE_BINARY_DIR}=/build")
                if(NOT _repro_real_source_dir STREQUAL CMAKE_SOURCE_DIR)
                    add_compile_options("-fdebug-prefix-map=${_repro_real_source_dir}=/src")
                endif()
                if(NOT _repro_real_binary_dir STREQUAL CMAKE_BINARY_DIR)
                    add_compile_options("-fdebug-prefix-map=${_repro_real_binary_dir}=/build")
                endif()
            endif()
        endif()

        check_cxx_compiler_flag("-ffile-compilation-dir=/build" REPRO_HAS_FILE_COMPILATION_DIR)
        if(REPRO_HAS_FILE_COMPILATION_DIR)
            add_compile_options("-ffile-compilation-dir=/build")
        else()
            check_cxx_compiler_flag("-fdebug-compilation-dir=/build" REPRO_HAS_DEBUG_COMPILATION_DIR)
            if(REPRO_HAS_DEBUG_COMPILATION_DIR)
                add_compile_options("-fdebug-compilation-dir=/build")
            endif()
        endif()

        add_compile_options(/Brepro)
        # /Brepro zeroes the PE timestamp and emits a deterministic PDB GUID.
        add_link_options(/Brepro /PDBALTPATH:%_PDB%)
    else()
        # Pure MSVC (cl.exe + link.exe)
        add_compile_options(
            /experimental:deterministic
            "/pathmap:${CMAKE_SOURCE_DIR}=/src"
            "/pathmap:${CMAKE_BINARY_DIR}=/build")
        if(NOT _repro_real_source_dir STREQUAL CMAKE_SOURCE_DIR)
            add_compile_options("/pathmap:${_repro_real_source_dir}=/src")
        endif()
        if(NOT _repro_real_binary_dir STREQUAL CMAKE_BINARY_DIR)
            add_compile_options("/pathmap:${_repro_real_binary_dir}=/build")
        endif()
        add_link_options(/Brepro /PDBALTPATH:%_PDB%)
    endif()
else()
    # Clang / GCC / MinGW / Android / Emscripten
    check_cxx_compiler_flag("-ffile-prefix-map=/a=/b" REPRO_HAS_FILE_PREFIX_MAP)
    if(REPRO_HAS_FILE_PREFIX_MAP)
        add_compile_options(
            "-ffile-prefix-map=${CMAKE_SOURCE_DIR}=/src"
            "-ffile-prefix-map=${CMAKE_BINARY_DIR}=/build")
        if(NOT _repro_real_source_dir STREQUAL CMAKE_SOURCE_DIR)
            add_compile_options("-ffile-prefix-map=${_repro_real_source_dir}=/src")
        endif()
        if(NOT _repro_real_binary_dir STREQUAL CMAKE_BINARY_DIR)
            add_compile_options("-ffile-prefix-map=${_repro_real_binary_dir}=/build")
        endif()
    else()
        check_cxx_compiler_flag("-fdebug-prefix-map=/a=/b" REPRO_HAS_DEBUG_PREFIX_MAP)
        if(REPRO_HAS_DEBUG_PREFIX_MAP)
            add_compile_options(
                "-fdebug-prefix-map=${CMAKE_SOURCE_DIR}=/src"
                "-fdebug-prefix-map=${CMAKE_BINARY_DIR}=/build")
            if(NOT _repro_real_source_dir STREQUAL CMAKE_SOURCE_DIR)
                add_compile_options("-fdebug-prefix-map=${_repro_real_source_dir}=/src")
            endif()
            if(NOT _repro_real_binary_dir STREQUAL CMAKE_BINARY_DIR)
                add_compile_options("-fdebug-prefix-map=${_repro_real_binary_dir}=/build")
            endif()
        endif()
        check_cxx_compiler_flag("-fmacro-prefix-map=/a=/b" REPRO_HAS_MACRO_PREFIX_MAP)
        if(REPRO_HAS_MACRO_PREFIX_MAP)
            add_compile_options(
                "-fmacro-prefix-map=${CMAKE_SOURCE_DIR}=/src"
                "-fmacro-prefix-map=${CMAKE_BINARY_DIR}=/build")
            if(NOT _repro_real_source_dir STREQUAL CMAKE_SOURCE_DIR)
                add_compile_options("-fmacro-prefix-map=${_repro_real_source_dir}=/src")
            endif()
            if(NOT _repro_real_binary_dir STREQUAL CMAKE_BINARY_DIR)
                add_compile_options("-fmacro-prefix-map=${_repro_real_binary_dir}=/build")
            endif()
        endif()
    endif()

    check_cxx_compiler_flag("-ffile-compilation-dir=/build" REPRO_HAS_FILE_COMPILATION_DIR)
    if(REPRO_HAS_FILE_COMPILATION_DIR)
        add_compile_options("-ffile-compilation-dir=/build")
    else()
        check_cxx_compiler_flag("-fdebug-compilation-dir=/build" REPRO_HAS_DEBUG_COMPILATION_DIR)
        if(REPRO_HAS_DEBUG_COMPILATION_DIR)
            add_compile_options("-fdebug-compilation-dir=/build")
        endif()
    endif()
endif()

if(DEFINED _repro_saved_try_compile_type AND NOT _repro_saved_try_compile_type STREQUAL "")
    set(CMAKE_TRY_COMPILE_TARGET_TYPE "${_repro_saved_try_compile_type}")
else()
    unset(CMAKE_TRY_COMPILE_TARGET_TYPE)
endif()
unset(_repro_saved_try_compile_type)
unset(_repro_real_source_dir)
unset(_repro_real_binary_dir)

# Linker and archive determinism
if(APPLE)
    check_linker_flag(CXX "LINKER:-reproducible" REPRO_HAS_LD_REPRODUCIBLE)
    if(REPRO_HAS_LD_REPRODUCIBLE)
        add_link_options("LINKER:-reproducible")
    else()
        check_linker_flag(CXX "LINKER:-no_uuid" REPRO_HAS_LD_NO_UUID)
        if(REPRO_HAS_LD_NO_UUID)
            add_link_options("LINKER:-no_uuid")
        endif()
    endif()
elseif(NOT WIN32 AND NOT EMSCRIPTEN)
    # Linux / Android ELF: deterministic content-based build ID.
    add_link_options("-Wl,--build-id=sha1")

    # Deterministic static archives: zero member timestamps, UIDs, and GIDs.
    set(CMAKE_C_ARCHIVE_CREATE "<CMAKE_AR> qcD <TARGET> <LINK_FLAGS> <OBJECTS>")
    set(CMAKE_CXX_ARCHIVE_CREATE "<CMAKE_AR> qcD <TARGET> <LINK_FLAGS> <OBJECTS>")
    set(CMAKE_C_ARCHIVE_APPEND "<CMAKE_AR> qD <TARGET> <LINK_FLAGS> <OBJECTS>")
    set(CMAKE_CXX_ARCHIVE_APPEND "<CMAKE_AR> qD <TARGET> <LINK_FLAGS> <OBJECTS>")
    if(CMAKE_RANLIB AND NOT CMAKE_RANLIB STREQUAL ":")
        set(CMAKE_C_ARCHIVE_FINISH "<CMAKE_RANLIB> -D <TARGET>")
        set(CMAKE_CXX_ARCHIVE_FINISH "<CMAKE_RANLIB> -D <TARGET>")
    endif()
endif()
