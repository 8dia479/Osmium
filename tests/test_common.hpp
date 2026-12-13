#pragma once
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#define OSMIUM_TEST(name) \
    static void name(); \
    struct name##_registrar { name##_registrar() { osmium_test::register_test(#name, &name); } }; \
    static name##_registrar name##_registrar_instance; \
    static void name()

namespace osmium_test {

struct TestCase { std::string name; void (*fn)(); };
inline std::vector<TestCase>& registry() { static std::vector<TestCase> r; return r; }
inline void register_test(const std::string& name, void (*fn)()) { registry().push_back({name, fn}); }

inline int failures = 0;
inline int checks = 0;

inline void check(bool cond, const std::string& msg, const char* file, int line) {
    ++checks;
    if (!cond) {
        ++failures;
        std::cerr << "[FAIL] " << file << ":" << line << "  " << msg << "\n";
    }
}

inline void check_near(float a, float b, float eps, const std::string& msg, const char* file, int line) {
    ++checks;
    float diff = std::fabs(a - b);
    if (diff > eps) {
        ++failures;
        std::cerr << "[FAIL] " << file << ":" << line << "  " << msg
                  << " (a=" << a << " b=" << b << " diff=" << diff << " eps=" << eps << ")\n";
    }
}

inline int run_all(const std::string& suite) {
    std::cout << "=== " << suite << " (" << registry().size() << " tests) ===\n";
    int failed_before = failures;
    for (auto& t : registry()) {
        try {
            t.fn();
            std::cout << "[OK]   " << t.name << "\n";
        } catch (const std::exception& e) {
            ++failures;
            std::cerr << "[EXC]  " << t.name << ": " << e.what() << "\n";
        } catch (...) {
            ++failures;
            std::cerr << "[EXC]  " << t.name << ": unknown exception\n";
        }
    }
    int suite_failed = failures - failed_before;
    std::cout << "=== " << suite << " result: " << (registry().size() - suite_failed)
              << "/" << registry().size() << " passed, " << suite_failed << " failed, "
              << checks << " checks ===\n";
    return suite_failed == 0 ? 0 : 1;
}

} // namespace osmium_test

#define CHECK(cond) osmium_test::check((cond), #cond, __FILE__, __LINE__)
#define CHECK_NEAR(a,b,eps) osmium_test::check_near((a),(b),(eps), #a " ~= " #b, __FILE__, __LINE__)
#define CHECK_TRUE(cond, msg) osmium_test::check((cond), (msg), __FILE__, __LINE__)
