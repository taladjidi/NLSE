add_library(nlse_cpu SHARED abi.cpp)
target_include_directories(nlse_cpu PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_options(nlse_cpu PRIVATE -Wall -Wextra -Wpedantic)
install(TARGETS nlse_cpu LIBRARY DESTINATION "${NLSE_LIB_INSTALL_DIR}")
