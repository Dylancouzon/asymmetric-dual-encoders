// S2. Read exactly one row. Callers own the scratch arrays until the row is consumed.
#include <unistd.h>
#include <cerrno>
#include <cstdint>
static thread_local int model_fd;
static thread_local uintptr_t origin;
struct ReadFailure {};
template<class T, size_t width>
static T *fetch(const T *p, T (&row)[width]) {
    auto offset = reinterpret_cast<uintptr_t>(p)-origin;
    size_t done = 0;
    while (done<sizeof(row)) {
        ssize_t n = pread(model_fd, reinterpret_cast<char*>(row)+done, sizeof(row)-done, offset+done);
        if (n < 0 && errno==EINTR) continue;
        if (n <= 0) throw ReadFailure{};
        done += n;
    }
    return row;
}
