#include "sample_buffer.hpp"

void SampleBuffer::push(const Sample& s) {
    std::lock_guard lock(mu_);
    ring_.push_back(s);
    while (ring_.size() > cfg::MAX_SAMPLES) {
        ring_.pop_front();
    }
}

void SampleBuffer::snapshot(
    std::vector<double>& times,
    std::array<std::vector<double>, cfg::VALUE_COUNT>& channels) const
{
    std::lock_guard lock(mu_);
    const std::size_t n = ring_.size();

    times.resize(n);
    for (auto& ch : channels) ch.resize(n);

    std::size_t i = 0;
    for (const auto& s : ring_) {
        times[i] = s.t;
        for (std::size_t k = 0; k < cfg::VALUE_COUNT; ++k) {
            channels[k][i] = s.v[k];
        }
        ++i;
    }
}
