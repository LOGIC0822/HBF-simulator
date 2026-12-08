#pragma once

#include <cstdint>
#include <functional>

namespace gpu_replay {

enum class Tensor { a, b, c };

// 一个 L2 缺失可以覆盖多个不相邻的行片段。
struct Access {
    std::uint64_t id;
    Tensor tensor;
    std::uint64_t offset;
    unsigned bytes_per_row;
    unsigned rows;
    unsigned stride;
};

class Supply {
public:
    using Event = std::function<void(double)>;  // Simulated nanoseconds.
    using Done = std::function<void(double, bool)>;

    virtual ~Supply() = default;
    virtual double now() const = 0;
    virtual void schedule(double time, Event event) = 0;
    virtual void run_until(const std::function<bool()>& completed) = 0;
    virtual void read(const Access& access, Done done) = 0;
    virtual void write(const Access& access, Done done) = 0;
};

}  // namespace gpu_replay
