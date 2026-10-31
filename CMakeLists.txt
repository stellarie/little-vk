cmake_minimum_required(VERSION 3.20)
project(little_vk C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Vulkan headers only. The C host loads the Vulkan loader at run time.
if(WIN32)
  set(VK_HEADERS "${CMAKE_SOURCE_DIR}/third_party/vulkan-headers/Vulkan-Headers-vulkan-sdk-1.4.309.0/include"
      CACHE PATH "Khronos Vulkan headers (include dir)")
  find_package(Vulkan QUIET)
  if(Vulkan_INCLUDE_DIR)
    set(VK_INCLUDE_DIRS "${Vulkan_INCLUDE_DIR}")
  elseif(EXISTS "${VK_HEADERS}/vulkan/vulkan.h")
    set(VK_INCLUDE_DIRS "${VK_HEADERS}")
  else()
    message(FATAL_ERROR "Vulkan headers not found: install the Vulkan SDK or set VK_HEADERS")
  endif()
  set(PLATFORM_SOURCE src/platform_win32.c)
else()
  find_package(Vulkan REQUIRED)
  set(VK_INCLUDE_DIRS ${Vulkan_INCLUDE_DIRS})
  set(PLATFORM_SOURCE src/platform_posix.c)
endif()
find_program(GLSLANG NAMES glslangValidator glslang
             DOC "glslang CLI that compiles GLSL to SPIR-V")
if(NOT GLSLANG)
  message(FATAL_ERROR "glslangValidator or glslang not found: install the glslang package")
endif()

add_library(little_vk SHARED src/vkhost.c ${PLATFORM_SOURCE})
target_include_directories(little_vk PRIVATE include src ${VK_INCLUDE_DIRS})
if(NOT WIN32)
  target_link_libraries(little_vk PRIVATE ${CMAKE_DL_LIBS})
endif()
set_target_properties(little_vk PROPERTIES C_VISIBILITY_PRESET hidden)
# The {sType} initializer idiom leaves the other fields zero on purpose.
target_compile_options(little_vk PRIVATE -O2 -Wall -Wextra -Werror -Wno-missing-field-initializers)
if(WIN32)
  # Static runtime so the DLL loads without the MinGW bin dir on PATH.
  target_link_options(little_vk PRIVATE -static)
endif()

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
