#include "Trajectory.hpp"

Trajectory::Trajectory(std::size_t capacity)
    : mRing(capacity == 0 ? 1 : capacity),
      mCapacity(capacity == 0 ? 1 : capacity)
{
    mView.reserve(mCapacity);
}

void Trajectory::clear() noexcept
{
    mCount = 0;
    mHead = 0;
}

void Trajectory::push(float x, float y, float z, float roll, double timestamp) noexcept
{
    mRing[mHead] = {x, y, z, roll, timestamp};
    mHead = (mHead + 1) % mCapacity;
    if (mCount < mCapacity) ++mCount;
}

const std::vector<TrajectoryPoint> &Trajectory::view()
{
    mView.clear();
    if (mCount == 0) return mView;

    std::size_t tail = (mHead + mCapacity - mCount) % mCapacity;
    for (std::size_t i = 0; i < mCount; ++i)
    {
        mView.push_back(mRing[(tail + i) % mCapacity]);
    }
    return mView;
}
