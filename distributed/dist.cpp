#include "dist.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <thread>

namespace osmium {
namespace dist {

static void set_err(std::string& dst, const std::string& msg) { dst = msg; }

DistContext::~DistContext() { close(); }

bool DistContext::send_all(const void* buf, std::size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    std::size_t sent = 0;
    while (sent < n) {
        ssize_t r = ::send(sock_, p + sent, n - sent, 0);
        if (r <= 0) { set_err(last_error_, "send failed"); return false; }
        sent += static_cast<std::size_t>(r);
    }
    return true;
}

bool DistContext::recv_all(void* buf, std::size_t n) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    std::size_t got = 0;
    while (got < n) {
        ssize_t r = ::recv(sock_, p + got, n - got, 0);
        if (r <= 0) { set_err(last_error_, "recv failed/closed"); return false; }
        got += static_cast<std::size_t>(r);
    }
    return true;
}

bool DistContext::init(const DistConfig& cfg) {
    close();
    cfg_ = cfg;
    if (cfg_.world_size != 2) { set_err(last_error_, "only world_size=2 supported"); return false; }
    if (cfg_.rank < 0 || cfg_.rank > 1) { set_err(last_error_, "rank must be 0 or 1"); return false; }

    if (cfg_.rank == 0) {
        listen_sock_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_sock_ < 0) { set_err(last_error_, "socket() failed"); return false; }
        int opt = 1;
        setsockopt(listen_sock_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(cfg_.port));
        addr.sin_addr.s_addr = inet_addr(cfg_.host.c_str());
        if (::bind(listen_sock_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            set_err(last_error_, std::string("bind failed: ") + std::strerror(errno));
            ::close(listen_sock_); listen_sock_ = -1; return false;
        }
        if (::listen(listen_sock_, 1) != 0) {
            set_err(last_error_, "listen failed");
            ::close(listen_sock_); listen_sock_ = -1; return false;
        }
        sockaddr_in peer{}; socklen_t plen = sizeof(peer);
        sock_ = ::accept(listen_sock_, reinterpret_cast<sockaddr*>(&peer), &plen);
        if (sock_ < 0) { set_err(last_error_, "accept failed"); return false; }
        // handshake
        uint32_t r = 99, other = 0;
        if (!send_all(&r, sizeof(r)) || !recv_all(&other, sizeof(other)) || other != 1) {
            set_err(last_error_, "handshake failed"); close(); return false;
        }
        return true;
    } else {
        // rank 1: connect with retries
        for (int attempt = 0; attempt < 100; ++attempt) {
            sock_ = ::socket(AF_INET, SOCK_STREAM, 0);
            if (sock_ < 0) { set_err(last_error_, "socket() failed"); return false; }
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_port = htons(static_cast<uint16_t>(cfg_.port));
            addr.sin_addr.s_addr = inet_addr(cfg_.host.c_str());
            if (::connect(sock_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
                uint32_t r = 1, other = 0;
                if (!send_all(&r, sizeof(r)) || !recv_all(&other, sizeof(other)) || other != 99) {
                    set_err(last_error_, "handshake failed"); close(); return false;
                }
                return true;
            }
            ::close(sock_); sock_ = -1;
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        set_err(last_error_, "connect retries exhausted");
        return false;
    }
}

void DistContext::close() {
    if (sock_ >= 0) { ::close(sock_); sock_ = -1; }
    if (listen_sock_ >= 0) { ::close(listen_sock_); listen_sock_ = -1; }
}

bool DistContext::allreduce_mean(std::vector<float>& data) {
    if (!is_initialized()) { set_err(last_error_, "not initialized"); return false; }
    uint32_t n = static_cast<uint32_t>(data.size());
    uint32_t peer_n = 0;
    // exchange sizes
    if (!send_all(&n, sizeof(n))) return false;
    if (!recv_all(&peer_n, sizeof(peer_n))) return false;
    if (peer_n != n) { set_err(last_error_, "allreduce size mismatch"); return false; }
    std::vector<float> peer(n, 0.0f);
    // deadlock-safe: rank 0 sends then recvs, rank 1 recvs then sends? for small buffers send may block but
    // OS buffers are usually enough; to be safe do it in order by rank.
    if (cfg_.rank == 0) {
        if (!send_all(data.data(), n * sizeof(float))) return false;
        if (!recv_all(peer.data(), n * sizeof(float))) return false;
    } else {
        if (!recv_all(peer.data(), n * sizeof(float))) return false;
        if (!send_all(data.data(), n * sizeof(float))) return false;
    }
    for (uint32_t i = 0; i < n; ++i) data[i] = 0.5f * (data[i] + peer[i]);
    return true;
}

bool DistContext::barrier() {
    uint32_t token = static_cast<uint32_t>(cfg_.rank + 1);
    uint32_t other = 0;
    if (cfg_.rank == 0) {
        if (!send_all(&token, sizeof(token))) return false;
        if (!recv_all(&other, sizeof(other))) return false;
    } else {
        if (!recv_all(&other, sizeof(other))) return false;
        if (!send_all(&token, sizeof(token))) return false;
    }
    return other > 0;
}

bool DistContext::broadcast(std::vector<uint8_t>& data, int root) {
    if (!is_initialized()) { set_err(last_error_, "not initialized"); return false; }
    uint32_t n = static_cast<uint32_t>(data.size());
    if (cfg_.rank == root) {
        if (!send_all(&n, sizeof(n))) return false;
        if (!send_all(data.data(), n)) return false;
    } else {
        uint32_t nn = 0;
        if (!recv_all(&nn, sizeof(nn))) return false;
        data.assign(nn, 0);
        if (!recv_all(data.data(), nn)) return false;
    }
    return true;
}

} // namespace dist
} // namespace osmium
