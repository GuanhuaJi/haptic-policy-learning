#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>

#include "LowPassFilter.hpp"

/* Listens for ASCII CSV pose+wrench packets in the format
       "t_sec,x_mm,y_mm,z_mm,roll_deg,valid,Fx,Fy,Fz,Tx,Ty,Tz\n"
   on a UDP socket and exposes the latest one to the foreground thread.
   Mirrors the wire format produced by the Ubuntu admittance controller so
   the haptic GUI can use the FANUC EE position as an attractor target and
   display the live force/torque readings. */
class UdpReceiver
{
public:
    struct Pose
    {
        double t = 0.0;
        double x_mm = 0.0;
        double y_mm = 0.0;
        double z_mm = 0.0;
        double roll_deg = 0.0;
        int valid = 0;
        double Fx = 0.0;
        double Fy = 0.0;
        double Fz = 0.0;
        double Tx = 0.0;
        double Ty = 0.0;
        double Tz = 0.0;
        std::chrono::steady_clock::time_point arrivedAt{};
        bool everReceived = false;
    };

    UdpReceiver() = default;
    ~UdpReceiver();

    UdpReceiver(const UdpReceiver &) = delete;
    UdpReceiver &operator=(const UdpReceiver &) = delete;

    bool open(const std::string &bindIp, std::uint16_t port);
    void close() noexcept;

    bool isOpen() const noexcept { return mActive; }

    /* Enable/disable F/T smoothing. When disabled the parsed Fx..Tz pass
       through unchanged. Re-enabling re-seeds the filter delay line from
       the next packet so there is no startup ramp from zero. Safe to call
       from any thread. */
    void setLpfEnabled(bool enabled) noexcept;
    bool isLpfEnabled() const noexcept { return mLpfEnabled.load(); }

    Pose latest() const;
    /* True when at least one well-formed packet has been parsed since open(). */
    bool hasEverReceived() const noexcept { return mEverReceived.load(); }
    /* True when the most recent successful packet arrived within `maxAge`. */
    bool isFresh(std::chrono::milliseconds maxAge) const;

private:
    void runLoop();

    bool mWsaStarted = false;
    std::atomic<bool> mActive{false};
    std::atomic<bool> mRunning{false};
    std::atomic<bool> mEverReceived{false};
    std::thread mThread;
    std::uintptr_t mSocket;

    mutable std::mutex mMutex;
    Pose mLatest;

    /* Per-axis LPF for the FANUC F/T values. The filters live on the receive
       thread and are stepped once per parsed packet, so the filtered values
       are what gets stored in mLatest (and consumed downstream by the GUI /
       press-time bias capture / haptic relay). Tune via lpf_config in
       LowPassFilter.hpp. */
    LowPassFilter mLpfFx, mLpfFy, mLpfFz;
    LowPassFilter mLpfTx, mLpfTy, mLpfTz;
    /* False until the first valid packet arrives; used to seed the filter
       state with the first sample so the output doesn't ramp from zero.
       Touched only on the receive thread. */
    bool mFiltersPrimed = false;
    /* Toggle (default on). Atomic so the GUI thread can flip it. */
    std::atomic<bool> mLpfEnabled{true};
    /* Set by setLpfEnabled() on an off->on transition; cleared by the
       receive thread when it re-primes the filters from the next packet. */
    std::atomic<bool> mLpfReprimePending{false};
};
