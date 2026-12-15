#cmake_minimum_required (VERSION 2.8)
set (CTEST_DO_SUBMIT ON)
set (CTEST_TEST_TYPE Nightly)

# Get input arguments
set (FAD_CONFIGURATION "$ENV{FAD_CONFIGURATION}")
set (FAD_SIZE "$ENV{FAD_SIZE}")
set (BASE_DIR "$ENV{BASE_DIR}")
set (DEPLOY_DIR "$ENV{DEPLOY_DIR}")

# What to build and test
set (CLEAN_BUILD FALSE)

set (CTEST_BUILD_OR_TEST "$ENV{BUILD_OR_TEST}")
if(CTEST_BUILD_OR_TEST MATCHES "build")
  set (DOWNLOAD_ALBANY FALSE)
  set (BUILD_ALBANY TRUE)
  set (TEST_ALBANY FALSE)
else()
  set (DOWNLOAD_ALBANY FALSE)
  set (BUILD_ALBANY FALSE)
  set (TEST_ALBANY TRUE)
endif()

# Begin User inputs:
set (CTEST_SITE "frontier" ) # generally the output of hostname
set (CTEST_DASHBOARD_ROOT "$ENV{TEST_DIRECTORY}" ) # writable path
set (CTEST_SCRIPT_DIRECTORY "$ENV{SCRIPT_DIRECTORY}" ) # where the scripts live
set (CTEST_CMAKE_GENERATOR "Unix Makefiles" ) # What is your compilation apps ?
set (CTEST_CONFIGURATION  Release) # What type of build do you want ?

set (INITIAL_LD_LIBRARY_PATH $ENV{LD_LIBRARY_PATH})

set (MPICH_DIR $ENV{MPICH_DIR})

set (CTEST_PROJECT_NAME "Albany" )
set (CTEST_SOURCE_NAME repos)
set (CTEST_BINARY_NAME build)

set (CTEST_SOURCE_DIRECTORY "/ccs/proj/cli193/automated_testing/${CTEST_SOURCE_NAME}")
set (CTEST_BINARY_DIRECTORY "${CTEST_DASHBOARD_ROOT}/${CTEST_BINARY_NAME}")

if (NOT EXISTS "${CTEST_SOURCE_DIRECTORY}")
  file (MAKE_DIRECTORY "${CTEST_SOURCE_DIRECTORY}")
endif ()
if (NOT EXISTS "${CTEST_BINARY_DIRECTORY}")
  file (MAKE_DIRECTORY "${CTEST_BINARY_DIRECTORY}")
endif ()

configure_file (${CTEST_SCRIPT_DIRECTORY}/CTestConfig.cmake
  ${CTEST_SOURCE_DIRECTORY}/CTestConfig.cmake COPYONLY)

execute_process(COMMAND bash delete_txt_files.sh 
                WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
set (TRILINOS_INSTALL "${DEPLOY_DIR}/builds/TrilinosInstall")
if (${FAD_CONFIGURATION} MATCHES "slfad")
  set (ALBANY_INSTALL "${DEPLOY_DIR}/builds/AlbanyInstall")
  set (ALBANY_BUILD_DIR "${CTEST_BINARY_DIRECTORY}/AlbBuildRocmGcc")
endif()
if (${FAD_CONFIGURATION} MATCHES "sfad" AND ${FAD_SIZE} MATCHES "12")
  set (ALBANY_INSTALL "${DEPLOY_DIR}/builds/AlbanyInstallSfad12")
  set (ALBANY_BUILD_DIR "${CTEST_BINARY_DIRECTORY}/AlbBuildRocmGccSfad12")
endif()
if (${FAD_CONFIGURATION} MATCHES "sfad" AND ${FAD_SIZE} MATCHES "24")
  set (ALBANY_INSTALL "${DEPLOY_DIR}/builds/AlbanyInstallSfad24")
  set (ALBANY_BUILD_DIR "${CTEST_BINARY_DIRECTORY}/AlbBuildRocmGccSfad24")
endif()

execute_process(COMMAND grep "Trilinos_C_COMPILER " ${TRILINOS_INSTALL}/lib64/cmake/Trilinos/TrilinosConfig.cmake
                WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
		RESULT_VARIABLE MPICC_RESULT
		OUTPUT_FILE "mpicc.txt")
execute_process(COMMAND bash get_mpicc.sh 
                WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
		RESULT_VARIABLE GET_MPICC_RESULT)
execute_process(COMMAND cat mpicc.txt 
                WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
		RESULT_VARIABLE GET_MPICC_RESULT
		OUTPUT_VARIABLE MPICC
		OUTPUT_STRIP_TRAILING_WHITESPACE)
#message("IKT mpicc = " ${MPICC}) 
set (MPICC cc)
set (HIPCC hipcc)
execute_process(COMMAND ${MPICC} -dumpversion 
                WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
		RESULT_VARIABLE COMPILER_VERSION_RESULT
		OUTPUT_VARIABLE COMPILER_VERSION
		OUTPUT_STRIP_TRAILING_WHITESPACE)
#message("IKT compiler version = " ${COMPILER_VERSION})
execute_process(COMMAND ${MPICC} --version 
                WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
		RESULT_VARIABLE COMPILER_RESULT
		OUTPUT_FILE "compiler.txt")
execute_process(COMMAND bash process_compiler.sh 
                WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
		RESULT_VARIABLE CHANGE_COMPILER_RESULT
		OUTPUT_VARIABLE COMPILER
		OUTPUT_STRIP_TRAILING_WHITESPACE)
#message("IKT compiler = " ${COMPILER})


find_program(UNAME NAMES uname)
macro(getuname name flag)
  exec_program("${UNAME}" ARGS "${flag}" OUTPUT_VARIABLE "${name}")
endmacro(getuname)

getuname(osname -s)
getuname(osrel  -r)
getuname(cpu    -m)

#message("IKT osname = " ${osname}) 
#message("IKT osrel = " ${osrel}) 
#message("IKT cpu = " ${cpu}) 

if (${FAD_CONFIGURATION} MATCHES "slfad")
  set (CTEST_BUILD_NAME "Albany-gcc-rocm")
endif()
if (${FAD_CONFIGURATION} MATCHES "sfad" AND ${FAD_SIZE} MATCHES "12")
  set (CTEST_BUILD_NAME "Albany-gcc-rocm-sfad12")
endif()
if (${FAD_CONFIGURATION} MATCHES "sfad" AND ${FAD_SIZE} MATCHES "24")
  set (CTEST_BUILD_NAME "Albany-gcc-rocm-sfad24")
endif()

set (CTEST_NIGHTLY_START_TIME "01:00:00 UTC")
set (CTEST_CMAKE_COMMAND "cmake")
set (CTEST_COMMAND "ctest -D ${CTEST_TEST_TYPE}")
# Sync output per target: interleaved compiler messages can be misparsed by CTest as errors
set (CTEST_BUILD_FLAGS "-j128 --output-sync=target")

find_program (CTEST_GIT_COMMAND NAMES git)

set (Albany_REPOSITORY_LOCATION https://github.com/sandialabs/Albany.git)
set (Trilinos_REPOSITORY_LOCATION https://github.com/trilinos/Trilinos.git)

if (CLEAN_BUILD)
  # Initial cache info
  set (CACHE_CONTENTS "
  SITE:STRING=${CTEST_SITE}
  CMAKE_TYPE:STRING=Release
  CMAKE_GENERATOR:INTERNAL=${CTEST_CMAKE_GENERATOR}
  TESTING:BOOL=OFF
  PRODUCT_REPO:STRING=${Albany_REPOSITORY_LOCATION}
  " )

  ctest_empty_binary_directory( "${CTEST_BINARY_DIRECTORY}" )
  file(WRITE "${CTEST_BINARY_DIRECTORY}/CMakeCache.txt" "${CACHE_CONTENTS}")
endif ()

set (CTEST_CHECKOUT_COMMAND)
set (CTEST_UPDATE_COMMAND "${CTEST_GIT_COMMAND}")
  
#
# Get Albany
#
if (DOWNLOAD_ALBANY)
  execute_process (COMMAND "${CTEST_GIT_COMMAND}" checkout master
    WORKING_DIRECTORY ${CTEST_SOURCE_DIRECTORY}/Albany
    OUTPUT_VARIABLE _out
    ERROR_VARIABLE _err
    RESULT_VARIABLE HAD_ERROR)
      
  message(STATUS "out: ${_out}")
  message(STATUS "err: ${_err}")
  message(STATUS "res: ${HAD_ERROR}")
  if (HAD_ERROR)
    message(FATAL_ERROR "Cannot clone Albany repository!")
  endif ()

  set (CTEST_UPDATE_COMMAND "${CTEST_GIT_COMMAND}")
    
  # Pull the repo
  execute_process (COMMAND "${CTEST_GIT_COMMAND}" pull
      WORKING_DIRECTORY ${CTEST_SOURCE_DIRECTORY}/Albany
      OUTPUT_VARIABLE _out
      ERROR_VARIABLE _err
      RESULT_VARIABLE HAD_ERROR)
  message(STATUS "Output of Albany pull: ${_out}")
  message(STATUS "Text sent to standard error stream: ${_err}")
  message(STATUS "command result status: ${HAD_ERROR}")
  if (HAD_ERROR)
    message(FATAL_ERROR "Cannot pull Albany!")
  endif ()
endif()

ctest_start(${CTEST_TEST_TYPE})


if (BUILD_ALBANY)

  # Configure the Albany build 
  #

  set (CONFIGURE_OPTIONS
    CDASH-ALBANY-FILE.TXT
    )

  if (NOT EXISTS "${ALBANY_BUILD_DIR}")
    file (MAKE_DIRECTORY ${ALBANY_BUILD_DIR})
  endif ()

  CTEST_CONFIGURE(
    BUILD "${ALBANY_BUILD_DIR}"
    SOURCE "${CTEST_SOURCE_DIRECTORY}/Albany"
    OPTIONS "${CONFIGURE_OPTIONS}"
    RETURN_VALUE HAD_ERROR
    )

  if (CTEST_DO_SUBMIT)
    ctest_submit (PARTS Configure
      RETURN_VALUE  S_HAD_ERROR
      )

    if (S_HAD_ERROR)
      message ("Cannot submit Albany configure results!")
    endif ()
  endif ()

  if (HAD_ERROR)
    message ("Cannot configure Albany build!")
  endif ()

  #
  # Build the rest of Albany and install everything
  #

  #set (CTEST_BUILD_TARGET all)
  set (CTEST_BUILD_TARGET install)

  MESSAGE("\nBuilding target: '${CTEST_BUILD_TARGET}' ...\n")

  CTEST_BUILD(
    BUILD "${ALBANY_BUILD_DIR}"
    RETURN_VALUE  HAD_ERROR
    NUMBER_ERRORS  BUILD_LIBS_NUM_ERRORS
    APPEND
    )

  if (CTEST_DO_SUBMIT)
    ctest_submit (PARTS Build
      RETURN_VALUE  S_HAD_ERROR
      )

    if (S_HAD_ERROR)
      message ("Cannot submit Albany build results!")
    endif ()

  endif ()

  if (HAD_ERROR)
    message ("Cannot build Albany!")
  endif ()

  if (BUILD_LIBS_NUM_ERRORS GREATER 0)
    message ("Encountered build errors in Albany build. Exiting!")
  endif ()
endif()

if (TEST_ALBANY)
  #
  # Run Albany tests
  #
  #  Over-write default limit for output posted to CDash site
  set(CTEST_CUSTOM_MAXIMUM_PASSED_TEST_OUTPUT_SIZE 5000000)
  set(CTEST_CUSTOM_MAXIMUM_FAILED_TEST_OUTPUT_SIZE 5000000)

  # Each srun is launched with "--time=5" (ALBANY_MPI_EXEC_LEADING_OPTIONS in
  # do-cmake-frontier-albany-*), so Slurm itself ends a hung job step after 5 min.
  # Keep the CTest timeout larger than that: if CTest kills srun first, the job
  # step keeps running and holds the node, and every later srun waits with
  # "Requested nodes are busy" until the batch job hits its time limit.
  set (CTEST_TEST_TIMEOUT 420)

  # Stop launching tests before the sbatch time limit so results still get
  # submitted to CDash (STOP_TIME is a time of day, set in test_albany_sbatch.sh).
  set (CTEST_TEST_STOP_TIME_ARGS)
  if (NOT "$ENV{CTEST_STOP_TIME}" STREQUAL "")
    set (CTEST_TEST_STOP_TIME_ARGS STOP_TIME "$ENV{CTEST_STOP_TIME}")
  endif ()

  CTEST_TEST(
    BUILD "${ALBANY_BUILD_DIR}"
    ${CTEST_TEST_STOP_TIME_ARGS}
    RETURN_VALUE  HAD_ERROR
    )

  if (CTEST_DO_SUBMIT)
    ctest_submit (PARTS Test
      RETURN_VALUE  S_HAD_ERROR
      )

    if (S_HAD_ERROR)
      message(FATAL_ERROR "Cannot submit Albany test results!")
    endif ()
  endif ()
endif ()


