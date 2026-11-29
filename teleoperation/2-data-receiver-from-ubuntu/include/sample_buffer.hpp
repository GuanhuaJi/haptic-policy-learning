#pragma once

#include <array>
#include <deque>
#include <mutex>
#include <vector>

#include "config.hpp"

struct Sample {
    double t;
    std::array<double, cfg::VALUE_COUNT> v;
};

class SampleBuffer {
public:
    void push(const Sample& s);

    void snapshot(
        std::vector<double>& times,
        std::array<std::vector<double>, cfg::VALUE_COUNT>& channels) const;

private:
    mutable std::mutex mu_;
    std::deque<Sample> ring_;
};
