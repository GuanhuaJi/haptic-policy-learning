#pragma once

#include <atomic>
#include <filesystem>
#include <thread>

class SampleBuffer;

class UdpReceiver {
public:
    UdpReceiver(SampleBuffer& buffer, std::filesystem::path log_path);
    ~UdpReceiver();

    UdpReceiver(const UdpReceiver&) = delete;
    UdpReceiver& operator=(const UdpReceiver&) = delete;

    void start();
    void stop();

private:
    void run();

    SampleBuffer&             buf_;
    std::filesystem::path     log_path_;
    std::atomic<bool>         running_{false};
    std::thread               thread_;
};
