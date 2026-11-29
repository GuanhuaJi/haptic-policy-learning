#pragma once

#include <cstddef>
#include <vector>

struct TrajectoryPoint
{
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    /* Stylus roll (gimbal[2], radians). Drives the ribbon's twist so a wrist
       rotation visibly rotates the trail. */
    float roll = 0.0f;
    double timestamp = 0.0;
};

class Trajectory
{
public:
    explicit Trajectory(std::size_t capacity);

    void clear() noexcept;
    void push(float x, float y, float z, float roll, double timestamp) noexcept;

    /* Oldest-first compacted view. The returned reference is valid until the
       next push() or clear() call. */
    const std::vector<TrajectoryPoint> &view();

private:
    std::vector<TrajectoryPoint> mRing;
    std::vector<TrajectoryPoint> mView;
    std::size_t mCapacity = 0;
    std::size_t mCount = 0;
    std::size_t mHead = 0;
};
