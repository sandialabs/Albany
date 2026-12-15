# Name the test with the directory name
get_filename_component(parentPath ${CMAKE_CURRENT_SOURCE_DIR} PATH)
get_filename_component(parentDirName ${parentPath} NAME)
get_filename_component(dirName ${CMAKE_CURRENT_SOURCE_DIR} NAME)
set (testNameRoot ${parentDirName}_${dirName})

# This variable will be set in the input files during the 'configure_file' call
if (ALBANY_PARALLEL_EXODUS)
  set (USE_SERIAL_MESH "true")
else ()
  # If there's no Iopx, we *must* have ALBANY_DECOMP defined (to decompose the mesh)
  # OR execute with only one rank.
  IF (NOT SEACAS_DECOMP)
    MESSAGE (FATAL_ERROR "Error! Cannot execute some FO_Test tests in parallel without Iopx or decomp from Trilinos.\n")
  ENDIF()
 set (USE_SERIAL_MESH "false")
endif()

####################################
###        FO dome tests         ###
####################################

IF(ALBANY_SEACAS)
  set(testName ${testNameRoot}_Dome)

  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/input_fo_dome.yaml
                 ${CMAKE_CURRENT_BINARY_DIR}/input_fo_dome.yaml COPYONLY)

  add_test(${testName}_SDBC ${Albany.exe} input_fo_dome.yaml)
  set_tests_properties(${testName}_SDBC PROPERTIES LABELS "LandIce;Forward")

  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/input_fo_domeAnalysis.yaml
                 ${CMAKE_CURRENT_BINARY_DIR}/input_fo_domeAnalysis.yaml COPYONLY)

  add_test(${testName}_Analysis ${Albany.exe} input_fo_dome.yaml)
  set_tests_properties(${testName}_Analysis PROPERTIES LABELS "LandIce;Forward")


  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/input_fo_dome_interpSurf.yaml
                ${CMAKE_CURRENT_BINARY_DIR}/input_fo_dome_interpSurf.yaml COPYONLY)

  add_test(${testName}_interpSurf ${Albany.exe} input_fo_dome_interpSurf.yaml)
  set_tests_properties(${testName}_interpSurf PROPERTIES LABELS "LandIce;Forward")
ENDIF()

####################################
###     Confined Shelf tets      ###
####################################

set(testName ${testNameRoot}_ConfinedShelf)

if (ALBANY_IFPACK2) 
  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/input_fo_confinedShelf.yaml
                 ${CMAKE_CURRENT_BINARY_DIR}/input_fo_confinedShelf.yaml COPYONLY)

  add_test(${testName} ${Albany.exe} input_fo_confinedShelf.yaml)
  set_tests_properties(${testName} PROPERTIES LABELS "LandIce;Forward")
endif()

set(testName ${testNameRoot}_ConfinedShelf_DepthIntBC)

if (ALBANY_IFPACK2) 
  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/input_fo_confinedShelf_depthIntBC.yaml
                 ${CMAKE_CURRENT_BINARY_DIR}/input_fo_confinedShelf_depthIntBC.yaml COPYONLY)

  add_test(${testName} ${Albany.exe} input_fo_confinedShelf_depthIntBC.yaml)
  set_tests_properties(${testName} PROPERTIES LABELS "LandIce;Forward")
endif()

####################################
###     Circular Shelf tets      ###
####################################

IF(ALBANY_SEACAS)
  set (testName ${testNameRoot}_CircularShelf)

  if (ALBANY_IFPACK2) 
    configure_file(${CMAKE_CURRENT_SOURCE_DIR}/input_fo_circularShelf.yaml
                   ${CMAKE_CURRENT_BINARY_DIR}/input_fo_circularShelf.yaml COPYONLY)

    add_test(${testName} ${Albany.exe} input_fo_circularShelf.yaml)
    set_tests_properties(${testName} PROPERTIES LABELS "LandIce;Forward")
  endif()
ENDIF()


########################################
###     Box mesh transient test      ###
########################################

if (ALBANY_OMEGAH)
  # Transient FO+H test on an extruded, small, structured MxN Omega_h basal box mesh, with analytic input fields.
  # Meant as a small test case for debugging/adaptivity (see also FO_GIS Humboldt transient Omega_h test).
  set (testName ${testNameRoot}_Box_Transient_Omega_h)
  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/input_fo_box_transient_omegah.yaml
                 ${CMAKE_CURRENT_BINARY_DIR}/input_fo_box_transient_omegah.yaml)
  add_test(${testName} ${Albany.exe} input_fo_box_transient_omegah.yaml)
  set_tests_properties(${testName}  PROPERTIES
    LABELS "LandIce;Forward;Omega_h")

  # The same box problem, with a thickness forcing that changes linearly in time: an expression
  # in t, and a time series in an Exodus file sampled from it, at times other than the time
  # steps. Linear interpolation is exact for this forcing, so the two tests must give the same
  # response. The file is written on the vertices of the basal mesh by make_box_forcing_series.
  set (testName ${testNameRoot}_Box_Transient_Omega_h_Forcing_Expr)
  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/input_fo_box_transient_omegah_forcing_expr.yaml
                 ${CMAKE_CURRENT_BINARY_DIR}/input_fo_box_transient_omegah_forcing_expr.yaml)
  add_test(${testName} ${Albany.exe} input_fo_box_transient_omegah_forcing_expr.yaml)
  set_tests_properties(${testName}  PROPERTIES
    LABELS "LandIce;Forward;Omega_h")

  if (ALBANY_EXODUS)
    add_executable(make_box_forcing_series make_box_forcing_series.cpp)
    target_link_libraries(make_box_forcing_series PRIVATE albanyLib)
    add_test(NAME ${testNameRoot}_Box_Forcing_Series_Setup
             COMMAND make_box_forcing_series 2 2 40.0 40.0)
    set_tests_properties(${testNameRoot}_Box_Forcing_Series_Setup
                         PROPERTIES LABELS "LandIce;Omega_h" FIXTURES_SETUP BoxForcingSeries)

    set (testName ${testNameRoot}_Box_Transient_Omega_h_Forcing_Series)
    configure_file(${CMAKE_CURRENT_SOURCE_DIR}/input_fo_box_transient_omegah_forcing_series.yaml
                   ${CMAKE_CURRENT_BINARY_DIR}/input_fo_box_transient_omegah_forcing_series.yaml)
    add_test(${testName} ${Albany.exe} input_fo_box_transient_omegah_forcing_series.yaml)
    set_tests_properties(${testName}  PROPERTIES
      LABELS "LandIce;Forward;Omega_h" FIXTURES_REQUIRED BoxForcingSeries)
  endif()

  # The same, with the basal mesh refined during the run ('Refine Only' adaptation), and a forcing
  # that is also linear in x and y. After each refinement, the input fields are remapped from the
  # initial mesh (this needs STK search): the expression is evaluated on the new nodes, and the
  # snapshots of the time series are interpolated from the initial mesh. Both are exact for this
  # forcing, so the two tests must give the same response. The expression test (and the file mesh
  # test below) also write the forcing on the initial mesh at each output ('Reference Mesh
  # Output', in VTK and in Exodus).
  if (ALBANY_STK_SEARCH)
    set (testName ${testNameRoot}_Box_Transient_Omega_h_Refine_Forcing_Expr)
    configure_file(${CMAKE_CURRENT_SOURCE_DIR}/input_fo_box_transient_omegah_refine_forcing_expr.yaml
                   ${CMAKE_CURRENT_BINARY_DIR}/input_fo_box_transient_omegah_refine_forcing_expr.yaml)
    add_test(${testName} ${SerialAlbany.exe} input_fo_box_transient_omegah_refine_forcing_expr.yaml)
    set_tests_properties(${testName}  PROPERTIES
      LABELS "LandIce;Forward;Omega_h;Adaptation")

    if (ALBANY_EXODUS)
      add_test(NAME ${testNameRoot}_Box_Forcing_Series_Linear_Setup
               COMMAND make_box_forcing_series 2 2 40.0 40.0 linear)
      set_tests_properties(${testNameRoot}_Box_Forcing_Series_Linear_Setup
                           PROPERTIES LABELS "LandIce;Omega_h" FIXTURES_SETUP BoxForcingSeriesLinear)

      set (testName ${testNameRoot}_Box_Transient_Omega_h_Refine_Forcing_Series)
      configure_file(${CMAKE_CURRENT_SOURCE_DIR}/input_fo_box_transient_omegah_refine_forcing_series.yaml
                     ${CMAKE_CURRENT_BINARY_DIR}/input_fo_box_transient_omegah_refine_forcing_series.yaml)
      add_test(${testName} ${SerialAlbany.exe} input_fo_box_transient_omegah_refine_forcing_series.yaml)
      set_tests_properties(${testName}  PROPERTIES
        LABELS "LandIce;Forward;Omega_h;Adaptation" FIXTURES_REQUIRED BoxForcingSeriesLinear)

      # The same forcing on a mesh of its own (a grid of triangles, 'Source Mesh: File'): the
      # snapshots are remapped from the grid at setup and after each refinement. This is exact
      # for this forcing too, so the response must be the same.
      add_test(NAME ${testNameRoot}_Box_Forcing_Series_Linear_File_Mesh_Setup
               COMMAND make_box_forcing_series 2 2 40.0 40.0 linear_file_mesh)
      set_tests_properties(${testNameRoot}_Box_Forcing_Series_Linear_File_Mesh_Setup
                           PROPERTIES LABELS "LandIce;Omega_h" FIXTURES_SETUP BoxForcingSeriesLinearFileMesh)

      set (testName ${testNameRoot}_Box_Transient_Omega_h_Refine_Forcing_File_Mesh)
      configure_file(${CMAKE_CURRENT_SOURCE_DIR}/input_fo_box_transient_omegah_refine_forcing_file_mesh.yaml
                     ${CMAKE_CURRENT_BINARY_DIR}/input_fo_box_transient_omegah_refine_forcing_file_mesh.yaml)
      add_test(${testName} ${SerialAlbany.exe} input_fo_box_transient_omegah_refine_forcing_file_mesh.yaml)
      set_tests_properties(${testName}  PROPERTIES
        LABELS "LandIce;Forward;Omega_h;Adaptation" FIXTURES_REQUIRED BoxForcingSeriesLinearFileMesh)
    endif()
  endif()

  # Same box problem with 5 layers and refinement adaptation (max edge length 0.45).
  set (testName ${testNameRoot}_Box_Transient_Omega_h_Refine_5Layers_MaxLen0.45)
  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/input_fo_box_transient_omegah_refine_5layers_maxLen0.45.yaml
                 ${CMAKE_CURRENT_BINARY_DIR}/input_fo_box_transient_omegah_refine_5layers_maxLen0.45.yaml)
  add_test(${testName} ${SerialAlbany.exe} input_fo_box_transient_omegah_refine_5layers_maxLen0.45.yaml)
  set_tests_properties(${testName}  PROPERTIES
    LABELS "LandIce;Forward;Omega_h;Adaptation")

  # Same box problem with 5 layers and refinement adaptation (max edge length 0.3).
  set (testName ${testNameRoot}_Box_Transient_Omega_h_Refine_5Layers_MaxLen0.3)
  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/input_fo_box_transient_omegah_refine_5layers_maxLen0.3.yaml
                 ${CMAKE_CURRENT_BINARY_DIR}/input_fo_box_transient_omegah_refine_5layers_maxLen0.3.yaml)
  add_test(${testName} ${SerialAlbany.exe} input_fo_box_transient_omegah_refine_5layers_maxLen0.3.yaml)
  set_tests_properties(${testName}  PROPERTIES
    LABELS "LandIce;Forward;Omega_h;Adaptation")

  # Same box problem restarted from the solution stored on a 128 triangle, 5 layer Omega_h mesh.
  set (testName ${testNameRoot}_Box_Transient_Omega_h_128Tri_Resume)
  file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/box22_0.45_5l_128tri.osh
       DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/input_fo_box_transient_omegah_128tri_resume.yaml
                 ${CMAKE_CURRENT_BINARY_DIR}/input_fo_box_transient_omegah_128tri_resume.yaml)
  add_test(${testName} ${SerialAlbany.exe} input_fo_box_transient_omegah_128tri_resume.yaml)
  set_tests_properties(${testName}  PROPERTIES
    LABELS "LandIce;Forward;Omega_h")

  # Same box problem restarted from the solution stored on a 192 triangle, 5 layer Omega_h mesh.
  set (testName ${testNameRoot}_Box_Transient_Omega_h_192Tri_Resume)
  file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/box22_0.3_5l_192tri.osh
       DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/input_fo_box_transient_omegah_192tri_resume.yaml
                 ${CMAKE_CURRENT_BINARY_DIR}/input_fo_box_transient_omegah_192tri_resume.yaml)
  add_test(${testName} ${SerialAlbany.exe} input_fo_box_transient_omegah_192tri_resume.yaml)
  set_tests_properties(${testName}  PROPERTIES
    LABELS "LandIce;Forward;Omega_h")

  if (ALBANY_MESHFIELDS)
    # Same box problem with adaptation driven by a MeshFields SPR error estimate.
    set (testName ${testNameRoot}_Box_Transient_Omega_h_Adapt)
    configure_file(${CMAKE_CURRENT_SOURCE_DIR}/input_fo_box_transient_omegah_adapt.yaml
                   ${CMAKE_CURRENT_BINARY_DIR}/input_fo_box_transient_omegah_adapt.yaml)
    add_test(${testName} ${SerialAlbany.exe} input_fo_box_transient_omegah_adapt.yaml)
    set_tests_properties(${testName}  PROPERTIES
      LABELS "LandIce;Forward;Omega_h;MeshFields;Adaptation")

    # Same, but with NOX row sum function scaling (the scaling must follow the adapted mesh)
    set (testName ${testNameRoot}_Box_Transient_Omega_h_Adapt_RowSumScaling)
    configure_file(${CMAKE_CURRENT_SOURCE_DIR}/input_fo_box_transient_omegah_adapt_rowsum.yaml
                   ${CMAKE_CURRENT_BINARY_DIR}/input_fo_box_transient_omegah_adapt_rowsum.yaml)
    add_test(${testName} ${SerialAlbany.exe} input_fo_box_transient_omegah_adapt_rowsum.yaml)
    set_tests_properties(${testName}  PROPERTIES
      LABELS "LandIce;Forward;Omega_h;MeshFields;Adaptation")
  endif()
endif()

####################################
###     MISMIP test case         ###
####################################

if (NOT ALBANY_PARALLEL_EXODUS)
	set (testNameDecompMesh ${testNameRoot}_MISMIP_2d_decompMesh)
  add_test (NAME ${testNameDecompMesh}
        COMMAND ${SerialSeacasDecomp.exe} -processors ${MPIMNP} mismip_2d.exo
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/../AsciiMeshes/MISMIP)
  set_tests_properties (${testNameDecompMesh} PROPERTIES FIXTURES_SETUP MismipMeshSetup2d)
endif()

IF(NOT Kokkos_ENABLE_CUDA)
  if (ALBANY_MESH_DEPENDS_ON_SOLUTION)
    set (testName ${testNameRoot}_MISMIP_Transient_Sensitivity_Impl)
    configure_file(${CMAKE_CURRENT_SOURCE_DIR}/input_mismip_transient_sensitivity.yaml
                    ${CMAKE_CURRENT_BINARY_DIR}/input_mismip_transient_sensitivity.yaml)
    add_test(${testName} ${Albany.exe} input_mismip_transient_sensitivity.yaml)
    set_tests_properties(${testName}  PROPERTIES LABELS "LandIce;Forward;Implcit" FIXTURES_REQUIRED MismipMeshSetup2d)

    if (ALBANY_ROL)
      # Transient optimization of the coupled FO-thickness problem (AlbanyAnalysis), with a misfit
      # of the thickness on the upper surface. The controls are the (log of the) friction
      # coefficient: a scalar (Mu), or a distributed field on the bed (basal_friction_log) with a
      # gradient regularization.
      #  - ROL driver (discrete adjoint of Backward Euler): Mu and Beta, Final Time response.
      #  - Tempus driver (adjoint sensitivities of Tempus, continuous adjoint): Mu, Final Time and
      #    Sum Over Times responses. Their adjoint jumps need the algebraic equations of the DAE
      #    (the velocity), which Albany gives to Tempus ("Algebraic Equations Mask").
      # Exact derivatives require ALBANY_MESH_DEPENDS_ON_SOLUTION.
      configure_file(${CMAKE_CURRENT_SOURCE_DIR}/input_mismip_transient_opt_mu.yaml
                      ${CMAKE_CURRENT_BINARY_DIR}/input_mismip_transient_opt_mu.yaml)
      configure_file(${CMAKE_CURRENT_SOURCE_DIR}/input_mismip_transient_opt_beta.yaml
                      ${CMAKE_CURRENT_BINARY_DIR}/input_mismip_transient_opt_beta.yaml)
      configure_file(${CMAKE_CURRENT_SOURCE_DIR}/input_mismip_transient_opt_mu_tempus_final_time.yaml
                      ${CMAKE_CURRENT_BINARY_DIR}/input_mismip_transient_opt_mu_tempus_final_time.yaml)
      configure_file(${CMAKE_CURRENT_SOURCE_DIR}/input_mismip_transient_opt_mu_tempus_sum_over_times.yaml
                      ${CMAKE_CURRENT_BINARY_DIR}/input_mismip_transient_opt_mu_tempus_sum_over_times.yaml)

      # The tests use the coarse MISMIP mesh (AsciiMeshes/MISMIP_coarse)
      if (NOT ALBANY_PARALLEL_EXODUS)
        set (testNameDecompMesh ${testNameRoot}_MISMIP_coarse_2d_decompMesh)
        add_test (NAME ${testNameDecompMesh}
              COMMAND ${SerialSeacasDecomp.exe} -processors ${MPIMNP} mismip_2d.exo
              WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/../AsciiMeshes/MISMIP_coarse)
        set_tests_properties (${testNameDecompMesh} PROPERTIES FIXTURES_SETUP MismipCoarseMeshSetup2d)
      endif()
      set (testName ${testNameRoot}_MISMIP_TransientOpt_Mu_ROL_FinalTime)
      add_test(${testName} ${AlbanyAnalysis.exe} input_mismip_transient_opt_mu.yaml)
      set_tests_properties(${testName}  PROPERTIES LABELS "LandIce;Transient;Analysis;ROL;FinalTime;Scalar" FIXTURES_REQUIRED MismipCoarseMeshSetup2d)
      set (testName ${testNameRoot}_MISMIP_TransientOpt_Beta_ROL_FinalTime)
      add_test(${testName} ${AlbanyAnalysis.exe} input_mismip_transient_opt_beta.yaml)
      set_tests_properties(${testName}  PROPERTIES LABELS "LandIce;Transient;Analysis;ROL;FinalTime;Distributed" FIXTURES_REQUIRED MismipCoarseMeshSetup2d)

      set (testName ${testNameRoot}_MISMIP_TransientOpt_Mu_Tempus_FinalTime)
      add_test(${testName} ${AlbanyAnalysis.exe} input_mismip_transient_opt_mu_tempus_final_time.yaml)
      set_tests_properties(${testName}  PROPERTIES LABELS "LandIce;Transient;Analysis;Tempus;FinalTime;Scalar" FIXTURES_REQUIRED MismipCoarseMeshSetup2d)

      set (testName ${testNameRoot}_MISMIP_TransientOpt_Mu_Tempus_SumOverTimes)
      add_test(${testName} ${AlbanyAnalysis.exe} input_mismip_transient_opt_mu_tempus_sum_over_times.yaml)
      set_tests_properties(${testName}  PROPERTIES LABELS "LandIce;Transient;Analysis;Tempus;SumOverTimes;Scalar" FIXTURES_REQUIRED MismipCoarseMeshSetup2d)

      # The same calibration, with the observed thickness read from a time series in an Exodus
      # file, at the response times ('Interpolation: Exact'): the result must not change.
      # The file is written by make_mismip_observation_series, from the nodes of the mesh.
      if (ALBANY_EXODUS)
        add_executable(make_mismip_observation_series make_mismip_observation_series.cpp)
        target_link_libraries(make_mismip_observation_series PRIVATE albanyLib)
        add_test(NAME ${testNameRoot}_MISMIP_Observation_Series_Setup
                 COMMAND make_mismip_observation_series ../AsciiMeshes/MISMIP_coarse/mismip_2d.exo
                                                        ../AsciiMeshes/MISMIP_coarse/thickness.ascii)
        set_tests_properties(${testNameRoot}_MISMIP_Observation_Series_Setup
                             PROPERTIES LABELS "LandIce" FIXTURES_SETUP MismipObservationSeries)

        configure_file(${CMAKE_CURRENT_SOURCE_DIR}/input_mismip_transient_opt_mu_tempus_sum_over_times_series.yaml
                        ${CMAKE_CURRENT_BINARY_DIR}/input_mismip_transient_opt_mu_tempus_sum_over_times_series.yaml)
        set (testName ${testNameRoot}_MISMIP_TransientOpt_Mu_Tempus_SumOverTimes_Series)
        add_test(${testName} ${AlbanyAnalysis.exe} input_mismip_transient_opt_mu_tempus_sum_over_times_series.yaml)
        set_tests_properties(${testName}  PROPERTIES LABELS "LandIce;Transient;Analysis;Tempus;SumOverTimes;Scalar"
                             FIXTURES_REQUIRED "MismipCoarseMeshSetup2d;MismipObservationSeries")
      endif()
    endif()
  else()
    set (testName ${testNameRoot}_MISMIP_Transient_Impl)
    configure_file(${CMAKE_CURRENT_SOURCE_DIR}/input_mismip_transient.yaml
                    ${CMAKE_CURRENT_BINARY_DIR}/input_mismip_transient.yaml)
    add_test(${testName} ${Albany.exe} input_mismip_transient.yaml)
    set_tests_properties(${testName}  PROPERTIES LABELS "LandIce;Forward;Implcit" FIXTURES_REQUIRED MismipMeshSetup2d)
  endif()

  # Dirichlet data that changes in time: the x velocity on the ice divide of the test above grows
  # piecewise linearly. The reference test prescribes it with a 'Time Dependent SDBC'. The other
  # reads it from a time series in an Exodus file, as a time-dependent input field prescribed as a
  # Dirichlet field (SDirichletField); the file is written by make_mismip_dirichlet_series, from the
  # nodes of the mesh. The two tests must give the same response.
  set (testName ${testNameRoot}_MISMIP_Transient_Impl_Dirichlet_TimeDep)
  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/input_mismip_transient_dirichlet_timedep.yaml
                  ${CMAKE_CURRENT_BINARY_DIR}/input_mismip_transient_dirichlet_timedep.yaml)
  add_test(${testName} ${Albany.exe} input_mismip_transient_dirichlet_timedep.yaml)
  set_tests_properties(${testName}  PROPERTIES LABELS "LandIce;Forward;Implcit" FIXTURES_REQUIRED MismipMeshSetup2d)

  if (ALBANY_EXODUS)
    add_executable(make_mismip_dirichlet_series make_mismip_dirichlet_series.cpp)
    target_link_libraries(make_mismip_dirichlet_series PRIVATE albanyLib)
    add_test(NAME ${testNameRoot}_MISMIP_Dirichlet_Series_Setup
             COMMAND make_mismip_dirichlet_series ../AsciiMeshes/MISMIP/mismip_2d.exo 1)
    set_tests_properties(${testNameRoot}_MISMIP_Dirichlet_Series_Setup
                         PROPERTIES LABELS "LandIce" FIXTURES_SETUP MismipDirichletSeries)

    set (testName ${testNameRoot}_MISMIP_Transient_Impl_Dirichlet_Series)
    configure_file(${CMAKE_CURRENT_SOURCE_DIR}/input_mismip_transient_dirichlet_series.yaml
                    ${CMAKE_CURRENT_BINARY_DIR}/input_mismip_transient_dirichlet_series.yaml)
    add_test(${testName} ${Albany.exe} input_mismip_transient_dirichlet_series.yaml)
    set_tests_properties(${testName}  PROPERTIES LABELS "LandIce;Forward;Implcit"
                         FIXTURES_REQUIRED "MismipMeshSetup2d;MismipDirichletSeries")
  endif()

  set (testName ${testNameRoot}_MISMIP_Transient_2d_Impl)
  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/input_mismip_transient_2d.yaml
                  ${CMAKE_CURRENT_BINARY_DIR}/input_mismip_transient_2d.yaml)
  add_test(${testName} ${Albany.exe} input_mismip_transient_2d.yaml)
  set_tests_properties(${testName}  PROPERTIES LABELS "LandIce;Forward;Implcit" FIXTURES_REQUIRED MismipMeshSetup2d)

  # The same test, with the forcing read from time series in Exodus files: linear interpolation,
  # a periodic record (with file times in days) and clamping past the record. The series give the
  # same forcing at the times the model is evaluated, so the responses must match the test above.
  # The files are written by make_mismip_forcing_series, from the nodes of the mesh. With STK
  # search, also from files on meshes of their own ('Source Mesh: File'): a coarser grid of
  # triangles, and a renumbered copy of the mesh.
  if (ALBANY_EXODUS)
    add_executable(make_mismip_forcing_series make_mismip_forcing_series.cpp)
    target_link_libraries(make_mismip_forcing_series PRIVATE albanyLib)
    add_test(NAME ${testNameRoot}_MISMIP_Forcing_Series_Setup
             COMMAND make_mismip_forcing_series ../AsciiMeshes/MISMIP/mismip_2d.exo)
    set_tests_properties(${testNameRoot}_MISMIP_Forcing_Series_Setup
                         PROPERTIES LABELS "LandIce" FIXTURES_SETUP MismipForcingSeries)

    set (mismip_series_variants series series_periodic series_clamp)
    if (ALBANY_STK_SEARCH)
      list (APPEND mismip_series_variants series_file_mesh series_renumbered)
    endif()
    foreach (variant IN LISTS mismip_series_variants)
      set (testName ${testNameRoot}_MISMIP_Transient_2d_Impl_${variant})
      configure_file(${CMAKE_CURRENT_SOURCE_DIR}/input_mismip_transient_2d_${variant}.yaml
                      ${CMAKE_CURRENT_BINARY_DIR}/input_mismip_transient_2d_${variant}.yaml)
      add_test(${testName} ${Albany.exe} input_mismip_transient_2d_${variant}.yaml)
      set_tests_properties(${testName} PROPERTIES LABELS "LandIce;Forward;Implcit"
                           FIXTURES_REQUIRED "MismipMeshSetup2d;MismipForcingSeries")
    endforeach()
  endif()

  set (testName ${testNameRoot}_MISMIP_Transient_Expl)
  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/input_mismip_transient_expl.yaml
                  ${CMAKE_CURRENT_BINARY_DIR}/input_mismip_transient_expl.yaml)
  add_test(${testName} ${Albany.exe} input_mismip_transient_expl.yaml)
  set_tests_properties(${testName}  PROPERTIES LABELS "LandIce;Forward;Explicit" FIXTURES_REQUIRED MismipMeshSetup2d)
ENDIF()

# Adaptive-mesh MISMIP tests (Omega_h + SPR, indicator: effective strain rate).
# The basal mesh is the coarse MISMIP mesh, converted from the exodus file to an osh file. The
# conversion classifies with the side sets only (the node sets cover the same boundary edges, so they
# would be overwritten anyway): the inputs mark boundary_side_set_1/2/3 (left, front, walls).
# A TIMEOUT bounds the run time, since adaptation can make a run much more expensive.
# TODO: add a regression block to the yaml files once reference values are available.
if (ALBANY_OMEGAH AND ALBANY_MESHFIELDS)
  set (testNameMismipOsh ${testNameRoot}_MISMIP_CreateOsh)
  add_test (NAME ${testNameMismipOsh}
        COMMAND ${OMEGAH_EXO2OSH} --classify-with side_sets mismip_2d.exo mismip_2d.osh
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/../AsciiMeshes/MISMIP_coarse)
  set_tests_properties (${testNameMismipOsh} PROPERTIES
        LABELS "LandIce;Forward;Omega_h;Adaptation"
        FIXTURES_SETUP MismipOshMeshSetup)

  # The nulladapt/refineonly variants are diagnostics: they skip the SPR error estimate
  # (nulladapt also skips the mesh change itself) to bisect where a run misbehaves.
  foreach (mismipAdaptInput input_mismip_transient_adapt input_mismip_transient_expl_adapt
                            input_mismip_transient_adapt_nulladapt input_mismip_transient_adapt_refineonly)
    set (testName ${testNameRoot}_${mismipAdaptInput})
    configure_file(${CMAKE_CURRENT_SOURCE_DIR}/${mismipAdaptInput}.yaml
                   ${CMAKE_CURRENT_BINARY_DIR}/${mismipAdaptInput}.yaml)
    add_test(${testName} ${SerialAlbany.exe} ${mismipAdaptInput}.yaml)
    set_tests_properties(${testName} PROPERTIES
          LABELS "LandIce;Forward;Omega_h;MeshFields;Adaptation"
          FIXTURES_REQUIRED MismipOshMeshSetup
          TIMEOUT 600)
  endforeach()
endif()



######################
###   HDSA tests   ###
######################

if (ALBANY_HDSA AND ALBANY_IFPACK2)
  set (testName ${testNameRoot}_HDSA_Piro)
  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/input_hdsa_piro.yaml
                 ${CMAKE_CURRENT_BINARY_DIR}/input_hdsa_piro.yaml)
  add_test(${testName} ${AlbanyAnalysis.exe} input_hdsa_piro.yaml)
  set_tests_properties(${testName} PROPERTIES LABELS "LandIce")

  set (testName ${testNameRoot}_HDSA_AdvDiff)
  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/input_hdsa_advDiff.yaml
                 ${CMAKE_CURRENT_BINARY_DIR}/input_hdsa_advDiff.yaml)
  add_test(${testName} ${AlbanyAnalysis.exe} input_hdsa_advDiff.yaml)
  set_tests_properties(${testName} PROPERTIES LABELS "LandIce")

  set (testName ${testNameRoot}_HDSA_AdvDiff_vec)
  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/input_hdsa_advDiff_vec.yaml
                 ${CMAKE_CURRENT_BINARY_DIR}/input_hdsa_advDiff_vec.yaml)
  add_test(${testName} ${AlbanyAnalysis.exe} input_hdsa_advDiff_vec.yaml)
  set_tests_properties(${testName} PROPERTIES LABELS "LandIce")

  set (testName ${testNameRoot}_HDSA_AdvDiff3D_vec)
  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/input_hdsa_advDiff3D_vec.yaml
                 ${CMAKE_CURRENT_BINARY_DIR}/input_hdsa_advDiff3D_vec.yaml)
  add_test(${testName} ${AlbanyAnalysis.exe} input_hdsa_advDiff3D_vec.yaml)
  set_tests_properties(${testName} PROPERTIES LABELS "LandIce")

endif()
