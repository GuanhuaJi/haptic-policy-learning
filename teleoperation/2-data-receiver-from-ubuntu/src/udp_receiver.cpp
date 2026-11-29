#include "udp_receiver.hpp"

#include "config.hpp"
#include "sample_buffer.hpp"

#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

#include <nlohmann/json.hpp>

#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>

using json = nlohmann::json;

namespace {

class WsaInit {
public:
    WsaInit() {
        WSADATA d;
        if (WSAStartup(MAKEWORD(2, 2), &d) != 0) {
            throw std::runtime_error("WSAStartup failed");
        }
    }
    ~WsaInit() { WSACleanup(); }
};

}

UdpReceiver::UdpReceiver(SampleBuffer& buffer, std::filesystem::path log_path)
    : buf_(buffer), log_path_(std::move(log_path)) {}

UdpReceiver::~UdpReceiver() { stop(); }

void UdpReceiver::start() {
    running_ = true;
    thread_  = std::thread(&UdpReceiver::run, this);
}

void UdpReceiver::stop() {
    if (!running_.exchange(false)) return;
    if (thread_.joinable()) thread_.join();
}

void UdpReceiver::run() {
    WsaInit wsa;

    SOCKET sock = ::socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (sock == INVALID_SOCKET) {
        std::cerr << "socket() failed: " << WSAGetLastError() << "\n";
        return;
    }

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(cfg::LISTEN_PORT);
    inet_pton(AF_INET, std::string(cfg::LISTEN_IP).c_str(), &addr.sin_addr);

    if (::bind(sock, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == SOCKET_ERROR) {
        std::cerr << "bind() failed on port " << cfg::LISTEN_PORT
                  << ": " << WSAGetLastError() << "\n";
        closesocket(sock);
        return;
    }

    DWORD timeout_ms = 200;
    setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO,
               reinterpret_cast<const char*>(&timeout_ms), sizeof(timeout_ms));

    std::cout << "Listening for JSON UDP packets on " << cfg::LISTEN_IP
              << ":" << cfg::LISTEN_PORT << "\n";
    std::cout << "Writing logs to " << log_path_.string() << "\n";

    std::ofstream log_file(log_path_, std::ios::app);

    constexpr int BUF_SZ = 65535;
    std::string buf(BUF_SZ, '\0');

    const auto t0 = std::chrono::steady_clock::now();

    while (running_) {
        sockaddr_in src{};
        int src_len = sizeof(src);
        int n = recvfrom(sock, buf.data(), BUF_SZ, 0,
                         reinterpret_cast<sockaddr*>(&src), &src_len);
        if (n == SOCKET_ERROR) {
            int err = WSAGetLastError();
            if (err == WSAETIMEDOUT) continue;
            std::cerr << "recvfrom() failed: " << err << "\n";
            break;
        }

        std::string_view payload_str(buf.data(), n);
        json payload;
        try {
            payload = json::parse(payload_str);
        } catch (...) {
            continue;
        }

        if (!payload.contains("values") || !payload["values"].is_array()) continue;
        const auto& vs = payload["values"];
        if (vs.size() != cfg::VALUE_COUNT) continue;

        Sample s;
        auto now = std::chrono::steady_clock::now();
        s.t = std::chrono::duration<double>(now - t0).count();
        for (std::size_t i = 0; i < cfg::VALUE_COUNT; ++i) {
            s.v[i] = vs[i].get<double>();
        }
        buf_.push(s);

        if (log_file.is_open()) {
            log_file << payload.dump() << "\n";
            log_file.flush();
        }
    }

    closesocket(sock);
}
