# Builds test/<name>.cu as a test harness executable and registers it with
# CTest. GLST_TEST_SOURCE_DIR gives the harness the repository root, so that a
# failure names its file relative to it. The test runs in the repository root,
# because the cubature reads its t-design files from SS31-Mar-2016/ relative to
# the working directory.
function(glst_add_test name)
  add_executable(${name}
    ${GLST_SOURCE_DIR}/test/${name}.cu
  )
  target_compile_definitions(${name} PRIVATE
    GLST_TEST_SOURCE_DIR="${GLST_SOURCE_DIR}"
  )
  target_link_libraries(${name}
    GLST
    utils
  )
  add_test(NAME ${name}
    COMMAND ${name}
    WORKING_DIRECTORY ${GLST_SOURCE_DIR}
  )
endfunction()

glst_add_test(test_harness_selftest)

# Three test cases of the self-test fail on purpose, so its exit code is 1. With
# these two patterns CTest judges the run by its output instead. The run is good
# when the harness counts exactly three failed test cases and when REQUIRE has
# left its test case.
set_tests_properties(test_harness_selftest PROPERTIES
  PASS_REGULAR_EXPRESSION "6 test cases, 3 failed"
  FAIL_REGULAR_EXPRESSION "REQUIRE did not leave the test case"
)

########################################################################
########################################################################
########################################################################
########################################################################

add_executable(full_example
  ${GLST_SOURCE_DIR}/test/full_example.cu
)
target_link_libraries(full_example
  GLST
  utils
)

add_executable(assign_atoms_hybrid
  ${GLST_SOURCE_DIR}/test/assign_atoms_hybrid.cu
)
target_link_libraries(assign_atoms_hybrid
  GLST
)

add_executable(cell_mapping_hybrid
  ${GLST_SOURCE_DIR}/test/cell_mapping_hybrid.cu
)
target_link_libraries(cell_mapping_hybrid
  GLST
)

add_executable(short_range_halo_plan
  ${GLST_SOURCE_DIR}/test/short_range_halo_plan.cu
)
target_link_libraries(short_range_halo_plan
  GLST
)

add_executable(short_range_halo_exchange
  ${GLST_SOURCE_DIR}/test/short_range_halo_exchange.cu
)
target_link_libraries(short_range_halo_exchange
  GLST
)

add_executable(calc_sf_hybrid
  ${GLST_SOURCE_DIR}/test/calc_sf_hybrid.cu
)
target_link_libraries(calc_sf_hybrid
  GLST
)

add_executable(reduce_tile_partition_ef
  ${GLST_SOURCE_DIR}/test/reduce_tile_partition_ef.cu
)
target_link_libraries(reduce_tile_partition_ef
  GLST
)

add_executable(hybrid_layout_correctness
  ${GLST_SOURCE_DIR}/test/hybrid_layout_correctness.cu
)
target_link_libraries(hybrid_layout_correctness
  GLST
)

add_executable(atom_storage_capacity
  ${GLST_SOURCE_DIR}/test/atom_storage_capacity.cu
)
target_link_libraries(atom_storage_capacity
  GLST
)

add_executable(global_atom_reference
  ${GLST_SOURCE_DIR}/test/global_atom_reference.cu
)
target_link_libraries(global_atom_reference
  GLST
)

add_executable(global_atom_scatter
  ${GLST_SOURCE_DIR}/test/global_atom_scatter.cu
)
target_link_libraries(global_atom_scatter
  GLST
)

# add_executable(setup_plan
#   ${GLST_SOURCE_DIR}/test/setup_plan.cu
# )
# target_link_libraries(setup_plan
#   GLST
# )

# add_test(NAME setup_plan COMMAND setup_plan)
