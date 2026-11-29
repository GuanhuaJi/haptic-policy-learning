#include "DatasetControlReceiver.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <winsock2.h>
#include <ws2tcpip.h>

namespace
{
    std::vector<std::string> splitPipe(std::string s)
    {
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' '))
        {
            s.pop_back();
        }

        std::vector<std::string> parts;
        std::size_t pos = 0;
        while (pos <= s.size())
        {
            std::size_t pipe = s.find('|', pos);
            if (pipe == std::string::npos)
            {
                parts.push_back(s.substr(pos));
                break;
            }
            parts.push_back(s.substr(pos, pipe - pos));
            pos = pipe + 1;
        }
        return parts;
    }

    bool parseInt64(const std::string &s, std::int64_t &out)
    {
        if (s.empty()) return false;
        char *end = nullptr;
        long long value = std::strtoll(s.c_str(), &end, 10);
        if (end == s.c_str() || *end != '\0') return false;
        out = static_cast<std::int64_t>(value);
        return true;
    }

    bool parseCommand(const char *data, int len, DatasetControlReceiver::Command &out)
    {
        std::vector<std::string> parts = splitPipe(std::string(data, data + len));
        if (parts.empty()) return false;

        std::int64_t wallNs = 0;
        if (parts[0] == "START")
        {
            if (parts.size() != 4) return false;
            if (!parseInt64(parts[3], wallNs)) return false;
            out.type = DatasetControlReceiver::Command::Type::Start;
            out.episodeId = parts[1];
            out.episodeDir = parts[2];
            out.wallNs = wallNs;
            return true;
        }
        if (parts[0] == "STOP")
        {
            if (parts.size() != 3) return false;
            if (!parseInt64(parts[2], wallNs)) return false;
            out.type = DatasetControlReceiver::Command::Type::Stop;
            out.episodeId = parts[1];
            out.episodeDir.clear();
            out.wallNs = wallNs;
            return true;
        }
        return false;
    }
}

DatasetControlReceiver::~DatasetControlReceiver()
{
    close();
}

bool DatasetControlReceiver::open(const std::string &bindIp, std::uint16_t port)
{
    close();

    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0)
    {
        std::fprintf(stderr, "DatasetControlReceiver: WSAStartup failed\n");
        return false;
    }
    mWsaStarted = true;

    SOCKET s = ::socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (s == INVALID_SOCKET)
    {
        std::fprintf(stderr, "DatasetControlReceiver: socket() failed: %d\n", WSAGetLastError());
        WSACleanup();
        mWsaStarted = false;
        return false;
    }

    sockaddr_in bindAddr = {};
    bindAddr.sin_family = AF_INET;
    bindAddr.sin_port = htons(port);
    if (InetPtonA(AF_INET, bindIp.c_str(), &bindAddr.sin_addr) != 1)
    {
        std::fprintf(stderr, "DatasetControlReceiver: bad bind IP '%s'\n", bindIp.c_str());
        closesocket(s);
        WSACleanup();
        mWsaStarted = false;
        return false;
    }

    if (::bind(s, reinterpret_cast<sockaddr *>(&bindAddr), sizeof(bindAddr)) == SOCKET_ERROR)
    {
        std::fprintf(stderr, "DatasetControlReceiver: bind on %s:%u failed: %d\n",
                     bindIp.c_str(), static_cast<unsigned>(port), WSAGetLastError());
        closesocket(s);
        WSACleanup();
        mWsaStarted = false;
        return false;
    }

    DWORD timeoutMs = 200;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO,
               reinterpret_cast<const char *>(&timeoutMs), sizeof(timeoutMs));

    mSocket = static_cast<std::uintptr_t>(s);
    mActive = true;
    mRunning = true;
    mThread = std::thread(&DatasetControlReceiver::runLoop, this);

    std::printf("DatasetControlReceiver: listening on %s:%u\n",
                bindIp.c_str(), static_cast<unsigned>(port));
    return true;
}

void DatasetControlReceiver::close() noexcept
{
    mRunning = false;
    if (mActive)
    {
        SOCKET s = static_cast<SOCKET>(mSocket);
        if (s != INVALID_SOCKET)
        {
            closesocket(s);
        }
    }
    if (mThread.joinable())
    {
        mThread.join();
    }
    if (mWsaStarted)
    {
        WSACleanup();
        mWsaStarted = false;
    }
    mActive = false;
}

bool DatasetControlReceiver::pop(Command &out)
{
    std::lock_guard<std::mutex> lock(mMutex);
    if (mQueue.empty()) return false;
    out = mQueue.front();
    mQueue.pop_front();
    return true;
}

void DatasetControlReceiver::runLoop()
{
    constexpr int kBufSize = 2048;
    char buf[kBufSize];

    SOCKET s = static_cast<SOCKET>(mSocket);
    sockaddr_in src;
    int srcLen = sizeof(src);

    while (mRunning.load())
    {
        int n = recvfrom(s, buf, kBufSize - 1, 0,
                         reinterpret_cast<sockaddr *>(&src), &srcLen);
        if (n == SOCKET_ERROR)
        {
            int err = WSAGetLastError();
            if (err == WSAETIMEDOUT) continue;
            if (!mRunning.load()) break;
            std::fprintf(stderr, "DatasetControlReceiver: recvfrom() failed: %d\n", err);
            break;
        }
        if (n <= 0) continue;

        Command command;
        if (!parseCommand(buf, n, command)) continue;

        {
            std::lock_guard<std::mutex> lock(mMutex);
            mQueue.push_back(command);
        }
    }
}
