#include "UdpReceiver.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include <winsock2.h>
#include <ws2tcpip.h>

namespace
{
    /* Parse a single CSV pose line into `out`. Returns true on success.
       Non-destructive: caller-owned buffer is not modified. */
    bool parseCsvLine(const char *data, int len, UdpReceiver::Pose &out)
    {
        std::string s(data, data + len);
        /* Tolerate a trailing newline / CR. */
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' '))
        {
            s.pop_back();
        }
        if (s.empty()) return false;

        constexpr int kFields = 12;
        double v[kFields] = {};
        int field = 0;
        std::size_t pos = 0;
        while (pos <= s.size() && field < kFields)
        {
            std::size_t comma = s.find(',', pos);
            std::string token = (comma == std::string::npos)
                                  ? s.substr(pos)
                                  : s.substr(pos, comma - pos);
            if (token.empty()) return false;

            char *end = nullptr;
            double parsed = std::strtod(token.c_str(), &end);
            if (end == token.c_str()) return false;
            v[field++] = parsed;

            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
        if (field != kFields) return false;

        out.t        = v[0];
        out.x_mm     = v[1];
        out.y_mm     = v[2];
        out.z_mm     = v[3];
        out.roll_deg = v[4];
        out.valid    = static_cast<int>(v[5]);
        out.Fx       = v[6];
        out.Fy       = v[7];
        out.Fz       = v[8];
        out.Tx       = v[9];
        out.Ty       = v[10];
        out.Tz       = v[11];
        return true;
    }
}

UdpReceiver::~UdpReceiver()
{
    close();
}

bool UdpReceiver::open(const std::string &bindIp, std::uint16_t port)
{
    close();

    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0)
    {
        std::fprintf(stderr, "UdpReceiver: WSAStartup failed\n");
        return false;
    }
    mWsaStarted = true;

    SOCKET s = ::socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (s == INVALID_SOCKET)
    {
        std::fprintf(stderr, "UdpReceiver: socket() failed: %d\n", WSAGetLastError());
        WSACleanup();
        mWsaStarted = false;
        return false;
    }

    sockaddr_in bind_addr = {};
    bind_addr.sin_family = AF_INET;
    bind_addr.sin_port = htons(port);
    if (InetPtonA(AF_INET, bindIp.c_str(), &bind_addr.sin_addr) != 1)
    {
        std::fprintf(stderr, "UdpReceiver: bad bind IP '%s'\n", bindIp.c_str());
        closesocket(s);
        WSACleanup();
        mWsaStarted = false;
        return false;
    }

    if (::bind(s, reinterpret_cast<sockaddr *>(&bind_addr), sizeof(bind_addr)) == SOCKET_ERROR)
    {
        std::fprintf(stderr, "UdpReceiver: bind on %s:%u failed: %d\n",
                     bindIp.c_str(), static_cast<unsigned>(port), WSAGetLastError());
        closesocket(s);
        WSACleanup();
        mWsaStarted = false;
        return false;
    }

    /* Short timeout so the recv loop checks mRunning periodically. */
    DWORD timeout_ms = 200;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO,
               reinterpret_cast<const char *>(&timeout_ms), sizeof(timeout_ms));

    mSocket = static_cast<std::uintptr_t>(s);
    mActive = true;
    mRunning = true;
    mFiltersPrimed = false;
    mLpfFx.reset();
    mLpfFy.reset();
    mLpfFz.reset();
    mLpfTx.reset();
    mLpfTy.reset();
    mLpfTz.reset();
    mThread = std::thread(&UdpReceiver::runLoop, this);

    std::printf("UdpReceiver: listening on %s:%u\n",
                bindIp.c_str(), static_cast<unsigned>(port));
    return true;
}

void UdpReceiver::close() noexcept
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

void UdpReceiver::runLoop()
{
    constexpr int kBufSize = 4096;
    char buf[kBufSize];

    SOCKET s = static_cast<SOCKET>(mSocket);
    sockaddr_in src;
    int src_len = sizeof(src);

    while (mRunning.load())
    {
        int n = recvfrom(s, buf, kBufSize - 1, 0,
                         reinterpret_cast<sockaddr *>(&src), &src_len);
        if (n == SOCKET_ERROR)
        {
            int err = WSAGetLastError();
            if (err == WSAETIMEDOUT) continue;
            if (!mRunning.load()) break;
            std::fprintf(stderr, "UdpReceiver: recvfrom() failed: %d\n", err);
            break;
        }
        if (n <= 0) continue;

        Pose parsed;
        if (!parseCsvLine(buf, n, parsed)) continue;

        /* Smooth the F/T values before exposing them. Skip entirely when the
           toggle is off so the operator gets the raw stream. On the first
           packet (or after an off->on toggle), seed the filter delay lines
           with the raw values so the output starts at the current
           measurement instead of ramping from zero. */
        if (mLpfEnabled.load())
        {
            bool reprime = mLpfReprimePending.exchange(false);
            if (!mFiltersPrimed || reprime)
            {
                mLpfFx.resetTo(parsed.Fx);
                mLpfFy.resetTo(parsed.Fy);
                mLpfFz.resetTo(parsed.Fz);
                mLpfTx.resetTo(parsed.Tx);
                mLpfTy.resetTo(parsed.Ty);
                mLpfTz.resetTo(parsed.Tz);
                mFiltersPrimed = true;
            }
            parsed.Fx = mLpfFx.process(parsed.Fx);
            parsed.Fy = mLpfFy.process(parsed.Fy);
            parsed.Fz = mLpfFz.process(parsed.Fz);
            parsed.Tx = mLpfTx.process(parsed.Tx);
            parsed.Ty = mLpfTy.process(parsed.Ty);
            parsed.Tz = mLpfTz.process(parsed.Tz);
        }
        else
        {
            /* Force a re-prime on the next enable so we don't carry stale
               history across the off interval. */
            mFiltersPrimed = false;
        }

        parsed.arrivedAt = std::chrono::steady_clock::now();
        parsed.everReceived = true;

        {
            std::lock_guard<std::mutex> lock(mMutex);
            mLatest = parsed;
        }
        mEverReceived.store(true);
    }
}

void UdpReceiver::setLpfEnabled(bool enabled) noexcept
{
    bool was = mLpfEnabled.exchange(enabled);
    if (!was && enabled)
    {
        /* Off->on: ask the receive thread to re-seed from the next packet
           so we don't slam the filter with a step from the stale state. */
        mLpfReprimePending.store(true);
    }
}

UdpReceiver::Pose UdpReceiver::latest() const
{
    std::lock_guard<std::mutex> lock(mMutex);
    return mLatest;
}

bool UdpReceiver::isFresh(std::chrono::milliseconds maxAge) const
{
    if (!mEverReceived.load()) return false;
    Pose p;
    {
        std::lock_guard<std::mutex> lock(mMutex);
        p = mLatest;
    }
    auto age = std::chrono::steady_clock::now() - p.arrivedAt;
    return age <= maxAge;
}
