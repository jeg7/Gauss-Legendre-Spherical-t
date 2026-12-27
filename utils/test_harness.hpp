// BEGINLICENSE
//
// This file is part of Gauss-Legendre-Spherical-t, which is distributed under
// the BSD 3-clause license, as described in the LICENSE file in the top level
// directory of this project.
//
// Author: James E. Gonzales II
//
// ENDLICENSE

#ifndef __UTILS_TEST_HARNESS__
#define __UTILS_TEST_HARNESS__

#include <cstddef>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

// A minimal test harness in the style of Catch2.
//
// A test file includes this header and defines its test cases:
//
//   TEST_CASE("addition") {
//     REQUIRE(1 + 1 == 2);
//     CHECK(2 + 2 == 4);
//   }
//
// CHECK reports a false expression and lets the test case continue. REQUIRE
// reports it and leaves the test case. This header defines main(), so only one
// source file of an executable can include it.

namespace glst_test {

// The registered test cases. names[i] is the name of functions[i].
std::vector<std::string> names;
std::vector<void (*)(void)> functions;

// The number of failed checks in the test case that is running.
unsigned int failure_count = 0;

// Adds a test case to the two lists. TEST_CASE calls this before main() starts,
// as the initializer of a global variable. The return value has no meaning.
int add_test_case(const char *name, void (*function)(void)) {
  names.push_back(name);
  functions.push_back(function);
  return 0;
}

// Returns file without the repository root in front of it, so that a failure in
// <root>/test/foo.cu is reported as test/foo.cu. glst_add_test() in
// test/CMakeLists.txt defines GLST_TEST_SOURCE_DIR as the root. A file outside
// the repository keeps its full name.
std::string relative_path(const std::string &file) {
  const std::string root = std::string(GLST_TEST_SOURCE_DIR) + "/";

  if (file.substr(0, root.size()) == root)
    return file.substr(root.size());

  return file;
}

// Returns passed. When passed is false, it also prints the failure as
// <file>:<line>: FAILED: <macro>(<expression>) and counts it.
bool check(const bool passed, const char *file, const int line,
           const char *macro, const char *expression) {
  if (!passed) {
    std::cout << relative_path(file) << ":" << line << ": FAILED: " << macro
              << "(" << expression << ")" << std::endl;
    failure_count++;
  }

  return passed;
}

} // namespace glst_test

// Builds a name that is unique within the file from prefix and the line number.
// The middle macro exists so that __LINE__ is replaced by its number before the
// two parts are joined.
#define GLST_TEST_JOIN_IMPL(prefix, line) prefix##line
#define GLST_TEST_JOIN(prefix, line) GLST_TEST_JOIN_IMPL(prefix, line)
#define GLST_TEST_NAME(prefix) GLST_TEST_JOIN(prefix, __LINE__)

// Declares the test function, registers it, and then opens its definition, so
// that the braces after TEST_CASE("name") become the function body.
#define TEST_CASE(name)                                                        \
  static void GLST_TEST_NAME(glst_test_function_)(void);                       \
  int GLST_TEST_NAME(glst_test_registered_) =                                  \
      glst_test::add_test_case(name, GLST_TEST_NAME(glst_test_function_));     \
  static void GLST_TEST_NAME(glst_test_function_)(void)

#define CHECK(expression)                                                      \
  glst_test::check(static_cast<bool>(expression), __FILE__, __LINE__, "CHECK", \
                   #expression)

// REQUIRE returns from the function it is written in, so it belongs in the body
// of a test case. The do-while makes the macro one statement, so that it also
// works as the only statement of an if or an else.
#define REQUIRE(expression)                                                    \
  do {                                                                         \
    if (!glst_test::check(static_cast<bool>(expression), __FILE__, __LINE__,   \
                          "REQUIRE", #expression))                             \
      return;                                                                  \
  } while (0)

// No argument runs every test case. --list prints the names. Any other argument
// runs the test cases whose name contains it. The exit code is EXIT_SUCCESS
// only when every test case that ran has passed.
int main(int argc, char **argv) {
  const std::string argument = (argc > 1) ? argv[1] : "";

  if (argument == "--list") {
    for (const std::string &name : glst_test::names)
      std::cout << name << std::endl;

    return EXIT_SUCCESS;
  }

  unsigned int run_count = 0;
  unsigned int failed_count = 0;

  for (std::size_t i = 0; i < glst_test::names.size(); i++) {
    if (glst_test::names[i].find(argument) == std::string::npos)
      continue;

    glst_test::failure_count = 0;

    try {
      glst_test::functions[i]();
    } catch (const std::exception &error) {
      std::cout << "FAILED: unexpected exception: " << error.what()
                << std::endl;
      glst_test::failure_count++;
    }

    run_count++;

    if (glst_test::failure_count > 0) {
      failed_count++;
      std::cout << "FAIL " << glst_test::names[i] << std::endl;
    } else
      std::cout << "PASS " << glst_test::names[i] << std::endl;
  }

  std::cout << run_count << " test cases, " << failed_count << " failed"
            << std::endl;

  return (failed_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}

#endif
