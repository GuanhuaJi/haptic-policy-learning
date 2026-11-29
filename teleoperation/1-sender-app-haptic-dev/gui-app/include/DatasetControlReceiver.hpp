#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>

class DatasetControlReceiver
{
public:
    struct Command
    {
        enum class Type
        {
            Start,
            Stop,
        };

        Type type = Type::Start;
        std::string episodeId;
        std::string episodeDir;
        std::int64_t wallNs = 0;
    };

    DatasetControlReceiver() = default;
    ~DatasetControlReceiver();

    DatasetControlReceiver(const DatasetControlReceiver &) = delete;
    DatasetControlReceiver &operator=(const DatasetControlReceiver &) = delete;

    bool open(const std::string &bindIp, std::uint16_t port);
    void close() noexcept;

    bool isOpen() const noexcept { return mActive; }
    bool pop(Command &out);

private:
    void runLoop();

    bool mWsaStarted = false;
    std::atomic<bool> mActive{false};
    std::atomic<bool> mRunning{false};
    std::thread mThread;
    std::uintptr_t mSocket = static_cast<std::uintptr_t>(~0ull);

    mutable std::mutex mMutex;
    std::deque<Command> mQueue;
};
