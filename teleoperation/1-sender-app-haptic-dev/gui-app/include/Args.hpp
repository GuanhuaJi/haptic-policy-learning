#pragma once

#include <cstdint>
#include <string>

class Args
{
public:
    Args(int argc, char **argv);

    const char *deviceName() const noexcept { return mDeviceName; }

    bool udpEnabled() const noexcept { return !mUdpHost.empty(); }
    const std::string &udpHost() const noexcept { return mUdpHost; }
    std::uint16_t udpPort() const noexcept { return mUdpPort; }

    /* External attractor target stream. The Ubuntu admittance controller
       echoes the FANUC EE pose to this port in the same ASCII CSV layout
       the GUI sends out. When packets arrive, the haptic attractor target
       follows them; otherwise it falls back to the haptic origin (0,0,0). */
    bool targetRxEnabled() const noexcept { return mTargetRxEnabled; }
    const std::string &targetBindIp() const noexcept { return mTargetBindIp; }
    std::uint16_t targetPort() const noexcept { return mTargetPort; }

    bool recorderControlEnabled() const noexcept { return mRecorderControlEnabled; }
    const std::string &recorderControlBindIp() const noexcept { return mRecorderControlBindIp; }
    std::uint16_t recorderControlPort() const noexcept { return mRecorderControlPort; }

private:
    const char *mDeviceName = nullptr;
    std::string mUdpHost = "192.168.1.201";
    std::uint16_t mUdpPort = 9000;

    bool mTargetRxEnabled = true;
    std::string mTargetBindIp = "0.0.0.0";
    std::uint16_t mTargetPort = 9001;

    bool mRecorderControlEnabled = true;
    std::string mRecorderControlBindIp = "127.0.0.1";
    std::uint16_t mRecorderControlPort = 9100;
};
