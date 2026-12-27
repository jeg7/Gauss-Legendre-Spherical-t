// BEGINLICENSE
//
// This file is part of Gauss-Legendre-Spherical-t, which is distributed under
// the BSD 3-clause license, as described in the LICENSE file in the top level
// directory of this project.
//
// Author: James E. Gonzales II
//
// ENDLICENSE

#include <test_harness.hpp>

#include <iostream>
#include <stdexcept>
#include <string>

// This file tests the harness from the outside. Three of its test cases fail on
// purpose, so the executable prints three FAIL lines and exits with 1.
// test/CMakeLists.txt tells CTest to judge the run by its output. The run is
// good when the output holds the line "6 test cases, 3 failed" and does not
// hold the line that one test case prints after its REQUIRE.

TEST_CASE("a_passing_test_case") {
  CHECK(1 + 1 == 2);
  REQUIRE(2 + 2 == 4);
}

TEST_CASE("fails_on_purpose_CHECK_reports_a_failure_and_continues") {
  CHECK(1 + 1 == 3);
  CHECK(2 + 2 == 5);
}

TEST_CASE("fails_on_purpose_REQUIRE_leaves_the_test_case") {
  REQUIRE(1 + 1 == 3);
  std::cout << "REQUIRE did not leave the test case" << std::endl;
}

TEST_CASE("fails_on_purpose_an_escaped_exception_fails_the_test_case") {
  throw std::runtime_error("thrown on purpose");
}

TEST_CASE("a_failure_does_not_carry_over_to_the_next_test_case") {
  CHECK(1 + 1 == 2);
}

TEST_CASE("a_file_is_named_relative_to_the_repository_root") {
  const std::string root = GLST_TEST_SOURCE_DIR;

  CHECK(glst_test::relative_path(__FILE__) == "test/test_harness_selftest.cu");
  CHECK(glst_test::relative_path(root + "/utils/foo.hpp") == "utils/foo.hpp");
  CHECK(glst_test::relative_path(root + "_other/foo.cu") ==
        root + "_other/foo.cu");
  CHECK(glst_test::relative_path("foo.cu") == "foo.cu");
}
