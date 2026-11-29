#include "UdpSender.hpp"

#include <cstdio>
#include <cstring>

#include <winsock2.h>
#include <ws2tcpip.h>

static_assert(sizeof(sockaddr_in) <= 16, "sockaddr_in must fit in mDest buffer");

UdpSender::~UdpSender()
{
    close();
}

bool UdpSender::open(const std::string &host, std::uint16_t port)
{
    close();

    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0)
    {
        std::fprintf(stderr, "UDP: WSAStartup failed\n");
        return false;
    }
    mWsaStarted = true;

    SOCKET s = ::socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (s == INVALID_SOCKET)
    {
        std::fprintf(stderr, "UDP: socket() failed: %d\n", WSAGetLastError());
        WSACleanup();
        mWsaStarted = false;
        return false;
    }

    sockaddr_in dest = {};
    dest.sin_family = AF_INET;
    dest.sin_port = htons(port);

    if (InetPtonA(AF_INET, host.c_str(), &dest.sin_addr) != 1)
    {
        addrinfo hints = {};
        hints.ai_family = AF_INET;
        hints.ai_socktype = SOCK_DGRAM;
        addrinfo *res = nullptr;
        if (getaddrinfo(host.c_str(), nullptr, &hints, &res) != 0 || res == nullptr)
        {
            std::fprintf(stderr, "UDP: cannot resolve host '%s'\n", host.c_str());
            closesocket(s);
            WSACleanup();
            mWsaStarted = false;
            return false;
        }
        dest.sin_addr = reinterpret_cast<sockaddr_in *>(res->ai_addr)->sin_addr;
        freeaddrinfo(res);
    }

    std::memcpy(mDest, &dest, sizeof(dest));
    mSocket = static_cast<std::uintptr_t>(s);
    mHost = host;
    mPort = port;
    mActive = true;

    std::printf("UDP: streaming to %s:%u\n", host.c_str(), static_cast<unsigned>(port));
    return true;
}

void UdpSender::close() noexcept
{
    if (mSocket != static_cast<std::uintptr_t>(INVALID_SOCKET))
    {
        closesocket(static_cast<SOCKET>(mSocket));
        mSocket = static_cast<std::uintptr_t>(INVALID_SOCKET);
    }
    if (mWsaStarted)
    {
        WSACleanup();
        mWsaStarted = false;
    }
    mActive = false;
}

void UdpSender::sendSample(double timestamp, double x, double y, double z, double yaw, bool valid)
{
    if (!mActive)
    {
        return;
    }

    char line[176];
    int n = std::snprintf(line, sizeof(line), "%.6f,%.4f,%.4f,%.4f,%.4f,%d\n",
                          timestamp, x, y, z, yaw, valid ? 1 : 0);
    if (n <= 0)
    {
        return;
    }
    if (n > static_cast<int>(sizeof(line)))
    {
        n = sizeof(line);
    }

    sockaddr_in dest;
    std::memcpy(&dest, mDest, sizeof(dest));
    ::sendto(static_cast<SOCKET>(mSocket), line, n, 0,
             reinterpret_cast<sockaddr *>(&dest), sizeof(dest));
}
