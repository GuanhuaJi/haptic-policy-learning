#pragma once

#include <cstdint>
#include <string>

class UdpSender
{
public:
    UdpSender() = default;
    ~UdpSender();

    UdpSender(const UdpSender &) = delete;
    UdpSender &operator=(const UdpSender &) = delete;

    /* Resolves host:port and opens a non-blocking UDP socket.
       Returns false on failure; the sender stays disabled. */
    bool open(const std::string &host, std::uint16_t port);
    void close() noexcept;

    bool isOpen() const noexcept { return mActive; }

    /* Sends one ASCII line "t,x,y,z,yaw,valid\n" (yaw degrees, -180..180,
       from intrinsic Euler Z extracted from HD_CURRENT_TRANSFORM; valid is
       0 or 1: 1 while the operator's foot pedal / S key is held).
       Drops on error (UDP is best-effort). The yaw parameter is kept
       generic so the call site decides the source. */
    void sendSample(double timestamp, double x, double y, double z, double yaw, bool valid);

private:
    bool mWsaStarted = false;
    bool mActive = false;
    std::uintptr_t mSocket = static_cast<std::uintptr_t>(~0ull); /* INVALID_SOCKET */
    /* sockaddr_in stored as raw bytes to avoid leaking <winsock2.h> here. */
    unsigned char mDest[16] = {0};
    std::string mHost;
    std::uint16_t mPort = 0;
};
