#include "Args.hpp"

#include <cstdlib>
#include <cstring>

Args::Args(int argc, char **argv)
{
    for (int i = 1; i < argc; ++i)
    {
        const char *a = argv[i];
        if (a == nullptr || a[0] == '\0')
        {
            continue;
        }

        if (std::strcmp(a, "--udp-host") == 0 && i + 1 < argc)
        {
            mUdpHost = argv[++i];
            continue;
        }
        if (std::strcmp(a, "--udp-port") == 0 && i + 1 < argc)
        {
            mUdpPort = static_cast<std::uint16_t>(std::atoi(argv[++i]));
            continue;
        }
        if (std::strcmp(a, "--target-bind") == 0 && i + 1 < argc)
        {
            mTargetBindIp = argv[++i];
            continue;
        }
        if (std::strcmp(a, "--target-port") == 0 && i + 1 < argc)
        {
            mTargetPort = static_cast<std::uint16_t>(std::atoi(argv[++i]));
            continue;
        }
        if (std::strcmp(a, "--no-target") == 0)
        {
            mTargetRxEnabled = false;
            continue;
        }
        if (std::strcmp(a, "--recorder-control-bind") == 0 && i + 1 < argc)
        {
            mRecorderControlBindIp = argv[++i];
            continue;
        }
        if (std::strcmp(a, "--recorder-control-port") == 0 && i + 1 < argc)
        {
            mRecorderControlPort = static_cast<std::uint16_t>(std::atoi(argv[++i]));
            continue;
        }
        if (std::strcmp(a, "--no-recorder-control") == 0)
        {
            mRecorderControlEnabled = false;
            continue;
        }

        if (a[0] != '-' && mDeviceName == nullptr)
        {
            mDeviceName = a;
        }
    }
}
