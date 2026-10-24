cmake_minimum_required(VERSION 3.20)
project(little_vk C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(VK_HEADERS "${CMAKE_SOURCE_DIR}/third_party/vulkan-headers/Vulkan-Headers-vulkan-sdk-1.4.309.0/include"
    CACHE PATH "Khronos Vulkan headers (include dir)")
set(GLSLANG "${CMAKE_SOURCE_DIR}/third_party/glslang/bin/glslang.exe"
    CACHE FILEPATH "glslang CLI that compiles GLSL to SPIR-V")

add_library(little_vk SHARED src/vkhost.c)
target_include_directories(little_vk PRIVATE include ${VK_HEADERS})
# The {sType} initializer idiom leaves the other fields zero on purpose.
target_compile_options(little_vk PRIVATE -O2 -Wall -Wextra -Werror -Wno-missing-field-initializers)
# Static runtime so the DLL loads without the scoop gcc bin dir on PATH.
target_link_options(little_vk PRIVATE -static-libgcc)

# shaders/variants.txt is the single list of compiled kernels.
# Python reads the same file to learn binding and push-constant sizes.
set(SHADER_DIR "${CMAKE_SOURCE_DIR}/shaders")
set(SHADER_OUT "${CMAKE_BINARY_DIR}/shaders")
file(MAKE_DIRECTORY "${SHADER_OUT}")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${SHADER_DIR}/variants.txt")
file(STRINGS "${SHADER_DIR}/variants.txt" VARIANT_LINES)
file(GLOB SHADER_HEADERS "${SHADER_DIR}/*.glsl")

set(ALL_SPV "")
foreach(line IN LISTS VARIANT_LINES)
  string(STRIP "${line}" line)
  if(line STREQUAL "" OR line MATCHES "^#")
    continue()
  endif()
  string(REPLACE "|" ";" f "${line}")
  list(GET f 0 vname)
  list(GET f 1 vsrc)
  list(LENGTH f flen)
  set(defs "")
  if(flen GREATER 4)
    list(GET f 4 vdefs)
    string(STRIP "${vdefs}" vdefs)
    if(NOT vdefs STREQUAL "")
      string(REPLACE " " ";" vdefs "${vdefs}")
      foreach(d IN LISTS vdefs)
        list(APPEND defs "-D${d}")
      endforeach()
    endif()
  endif()
  set(out "${SHADER_OUT}/${vname}.spv")
  add_custom_command(
    OUTPUT "${out}"
    COMMAND "${GLSLANG}" -V --target-env vulkan1.3 "-I${SHADER_DIR}" ${defs}
            "${SHADER_DIR}/${vsrc}" -o "${out}"
    DEPENDS "${SHADER_DIR}/${vsrc}" ${SHADER_HEADERS}
    COMMENT "glslang ${vname}"
    VERBATIM)
  list(APPEND ALL_SPV "${out}")
endforeach()
add_custom_target(shaders ALL DEPENDS ${ALL_SPV})
