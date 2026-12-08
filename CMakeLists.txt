# Cross-platform build of the launcher. On Windows:
#   cmake -S . -B build && cmake --build build --config Release
# On Linux, `make` remains the short path.
cmake_minimum_required(VERSION 3.16)
project(blyat_engine C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

add_executable(blyat-engine src/blyat.c)
# Put the binary at build/blyat-engine(.exe) for every generator, where the Python tools look for it.
set_target_properties(blyat-engine PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/build
    RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_SOURCE_DIR}/build
    RUNTIME_OUTPUT_DIRECTORY_DEBUG ${CMAKE_SOURCE_DIR}/build)

add_executable(quote-test tests/quote_test.c)
set_target_properties(quote-test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/build
    RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_SOURCE_DIR}/build
    RUNTIME_OUTPUT_DIRECTORY_DEBUG ${CMAKE_SOURCE_DIR}/build)

if(WIN32)
  target_link_libraries(blyat-engine PRIVATE shell32)
  target_link_libraries(quote-test PRIVATE shell32)
  # UTF-8 source and execution character sets; no deprecation noise for the standard C library.
  target_compile_definitions(blyat-engine PRIVATE _CRT_SECURE_NO_WARNINGS)
  target_compile_definitions(quote-test PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()
if(MSVC)
  target_compile_options(blyat-engine PRIVATE /W4 /utf-8)
  target_compile_options(quote-test PRIVATE /W4 /utf-8)
else()
  target_compile_options(blyat-engine PRIVATE -Wall -Wextra -Wpedantic)
  target_compile_options(quote-test PRIVATE -Wall -Wextra -Wpedantic)
endif()
