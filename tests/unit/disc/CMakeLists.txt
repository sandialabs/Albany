get_filename_component(parentPath ${CMAKE_CURRENT_SOURCE_DIR} PATH)
get_filename_component(parentDirName ${parentPath} NAME)
get_filename_component(dirName ${CMAKE_CURRENT_SOURCE_DIR} NAME)
set (testNameRoot ${parentDirName}_${dirName})

# Reading time series of nodal fields from Exodus files, and the check of the file's mesh
if (ALBANY_EXODUS)
  create_unit_test (NAME    ExodusTimeSeriesReader
                    PREFIX  ${testNameRoot}
                    SOURCES ExodusTimeSeriesReader.cpp)
endif()

# Interpolation weights between distributed simplex meshes (RemapBuilder), and their remapper
if (ALBANY_STK_SEARCH)
  create_unit_test (NAME    RemapBuilder
                    PREFIX  ${testNameRoot}
                    SOURCES RemapBuilder.cpp)
endif()

add_subdirectory(extruded)
add_subdirectory(stk)
if (ENABLE_OMEGAH)
  add_subdirectory(omegah)
endif()
