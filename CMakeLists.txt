cmake_minimum_required(VERSION 3.20)
project(ObscuraRT VERSION 0.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "ObscuraRT targets Linux only (V4L2 capture).")
endif()

option(OBSCURA_BUILD_TESTS "Build the GPU self-test" ON)
option(OBSCURA_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
if(OBSCURA_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=undefined)
  add_link_options(-fsanitize=address,undefined)
endif()

find_package(Vulkan REQUIRED COMPONENTS glslc)
find_package(glfw3 3.3 REQUIRED)

# Optional: libjpeg-turbo for MJPEG cameras (Ubuntu: libturbojpeg0-dev)
find_path(TURBOJPEG_INCLUDE_DIR turbojpeg.h)
find_library(TURBOJPEG_LIBRARY NAMES turbojpeg)
if(TURBOJPEG_INCLUDE_DIR AND TURBOJPEG_LIBRARY)
  message(STATUS "MJPEG input: enabled (${TURBOJPEG_LIBRARY})")
  set(OBSCURA_HAVE_TURBOJPEG ON)
else()
  message(STATUS "MJPEG input: disabled (install libturbojpeg0-dev to enable)")
  set(OBSCURA_HAVE_TURBOJPEG OFF)
endif()

# Optional: ncnn with Vulkan, for ML detectors on the shared device (M3).
# Built from source into third_party/ncnn-install (see BUILD.md), or set ncnn_DIR.
option(OBSCURA_WITH_NCNN "Use ncnn if found" ON)
set(OBSCURA_HAVE_NCNN OFF)
if(OBSCURA_WITH_NCNN)
  find_package(ncnn CONFIG QUIET
               HINTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ncnn-install/lib/cmake/ncnn")
  if(ncnn_FOUND AND NCNN_VULKAN)
    message(STATUS "ncnn: enabled (${ncnn_DIR}, Vulkan)")
    set(OBSCURA_HAVE_NCNN ON)
  elseif(ncnn_FOUND)
    message(STATUS "ncnn: found without Vulkan support, not used (rebuild with -DNCNN_VULKAN=ON)")
  else()
    message(STATUS "ncnn: not found (optional; detectors disabled)")
  endif()
endif()

# ---- shaders: GLSL -> SPIR-V, embedded into the binary as uint32 arrays
set(SHADER_OUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders")
set(SHADERS shaders/yuyv_to_rgba.comp shaders/anonymize.comp shaders/anonymize_serial.comp shaders/anonymize_blur.comp
            shaders/rgba_to_yuyv.comp)
set(SHADER_INCS)
foreach(src ${SHADERS})
  get_filename_component(name ${src} NAME)
  set(out "${SHADER_OUT_DIR}/${name}.spv.inc")
  add_custom_command(
    OUTPUT ${out}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${SHADER_OUT_DIR}
    COMMAND Vulkan::glslc --target-env=vulkan1.2 -O -Werror -mfmt=num
            -o ${out} ${CMAKE_CURRENT_SOURCE_DIR}/${src}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${src}
    COMMENT "glslc ${name}"
    VERBATIM)
  list(APPEND SHADER_INCS ${out})
endforeach()
add_custom_target(obscura_shaders DEPENDS ${SHADER_INCS})

# ---- version string
find_package(Git QUIET)
set(OBSCURA_GIT_REV "unknown")
if(GIT_FOUND AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.git")
  execute_process(COMMAND ${GIT_EXECUTABLE} describe --always --dirty
                  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                  OUTPUT_VARIABLE OBSCURA_GIT_REV OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
endif()

# ---- core library (everything except main and the window)
add_library(obscura_core STATIC
  src/vulkan_context.cpp
  src/frame_pipeline.cpp
  src/frame_source.cpp
  src/detector.cpp
  src/reference.cpp
  src/mjpeg.cpp
  src/ncnn_device.cpp
  src/frame_sink.cpp
  src/event_log.cpp
  src/pixel_convert.cpp
  src/yunet_decode.cpp
  src/eval.cpp
  src/yunet_detector.cpp)
add_dependencies(obscura_core obscura_shaders)
target_include_directories(obscura_core PUBLIC include PRIVATE ${SHADER_OUT_DIR})
target_link_libraries(obscura_core PUBLIC Vulkan::Vulkan)
if(OBSCURA_HAVE_TURBOJPEG)
  target_compile_definitions(obscura_core PRIVATE OBSCURA_HAVE_TURBOJPEG)
  target_include_directories(obscura_core PRIVATE ${TURBOJPEG_INCLUDE_DIR})
  target_link_libraries(obscura_core PRIVATE ${TURBOJPEG_LIBRARY})
endif()
if(OBSCURA_HAVE_NCNN)
  target_compile_definitions(obscura_core PRIVATE OBSCURA_HAVE_NCNN)
  target_link_libraries(obscura_core PRIVATE ncnn)
endif()
target_compile_options(obscura_core PRIVATE -Wall -Wextra -Wno-missing-field-initializers)

add_executable(obscura_rt src/main.cpp src/presenter.cpp)
target_link_libraries(obscura_rt PRIVATE obscura_core glfw)
target_compile_definitions(obscura_rt PRIVATE
  OBSCURA_VERSION="${PROJECT_VERSION}-dev" OBSCURA_GIT_REV="${OBSCURA_GIT_REV}")
target_compile_options(obscura_rt PRIVATE -Wall -Wextra -Wno-missing-field-initializers)

add_executable(obscura_eval src/eval_main.cpp)
target_link_libraries(obscura_eval PRIVATE obscura_core)
target_compile_options(obscura_eval PRIVATE -Wall -Wextra -Wno-missing-field-initializers)

if(OBSCURA_BUILD_TESTS)
  enable_testing()
  add_executable(obscura_selftest tests/selftest.cpp)
  target_link_libraries(obscura_selftest PRIVATE obscura_core)
  add_test(NAME gpu_selftest COMMAND obscura_selftest)
endif()

# ---- install + .deb (cmake --install build; cd build && cpack -G DEB)
set(CMAKE_INSTALL_DOCDIR share/doc/obscura-rt CACHE PATH "documentation directory")
include(GNUInstallDirs)
if(CMAKE_INSTALL_PREFIX STREQUAL "/usr")
  set(OBSCURA_CONF_DIR "/etc/obscura-rt")
else()
  set(OBSCURA_CONF_DIR "${CMAKE_INSTALL_FULL_SYSCONFDIR}/obscura-rt")
endif()
set(OBSCURA_SYSTEMD_DIR "lib/systemd/system" CACHE STRING "systemd unit directory (relative to the prefix, or absolute)")
configure_file(packaging/obscura-rt.service.in packaging/obscura-rt.service @ONLY)
configure_file(packaging/obscura-rt.conf.in packaging/obscura-rt.conf @ONLY)
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/packaging/conffiles "${OBSCURA_CONF_DIR}/obscura-rt.conf\n")
install(TARGETS obscura_rt obscura_eval RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/packaging/obscura-rt.service DESTINATION ${OBSCURA_SYSTEMD_DIR})
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/packaging/obscura-rt.conf DESTINATION ${OBSCURA_CONF_DIR})
install(FILES README.md QUICKSTART.md ARCHITECTURE.md CHANGELOG.md LICENSE DESTINATION ${CMAKE_INSTALL_DOCDIR})
install(PROGRAMS tools/summarize.py DESTINATION ${CMAKE_INSTALL_DATADIR}/obscura-rt/tools)
if(OBSCURA_HAVE_NCNN AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/models/yunet/yunet.ncnn.param)
  install(FILES models/yunet/yunet.ncnn.param models/yunet/yunet.ncnn.bin
          DESTINATION ${CMAKE_INSTALL_DATADIR}/obscura-rt/yunet)
endif()

set(CPACK_PACKAGE_NAME obscura-rt)
set(CPACK_PACKAGE_VENDOR "WlayerX")
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "On-device video anonymization with Vulkan compute")
set(CPACK_PACKAGE_CONTACT "ObscuraRT maintainers <https://github.com/WlayerX/ObscuraRT/issues>")
set(CPACK_RESOURCE_FILE_LICENSE ${CMAKE_CURRENT_SOURCE_DIR}/LICENSE)
set(CPACK_PACKAGING_INSTALL_PREFIX ${CMAKE_INSTALL_PREFIX})  # the unit and config name absolute paths under it
set(CPACK_DEBIAN_FILE_NAME DEB-DEFAULT)
set(CPACK_DEBIAN_PACKAGE_SECTION video)
set(CPACK_DEBIAN_PACKAGE_HOMEPAGE "https://github.com/WlayerX/ObscuraRT")
set(CPACK_DEBIAN_PACKAGE_SHLIBDEPS ON)
set(CPACK_DEBIAN_PACKAGE_RECOMMENDS "mesa-vulkan-drivers | vulkan-icd")
set(CPACK_DEBIAN_PACKAGE_SUGGESTS "v4l2loopback-dkms, ffmpeg")
set(CPACK_DEBIAN_PACKAGE_CONTROL_EXTRA ${CMAKE_CURRENT_BINARY_DIR}/packaging/conffiles)  # keep local edits on upgrade
set(CPACK_STRIP_FILES ON)
set(CPACK_GENERATOR TGZ)
include(CPack)
