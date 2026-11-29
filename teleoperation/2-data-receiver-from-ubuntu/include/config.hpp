#pragma once

#include <cstddef>
#include <string_view>

namespace cfg {

inline constexpr std::string_view LISTEN_IP = "0.0.0.0";
inline constexpr unsigned short  LISTEN_PORT = 57500;

inline constexpr std::size_t VALUE_COUNT = 24;
inline constexpr std::size_t ROWS = 3;
inline constexpr std::size_t COLS = 8;

inline constexpr std::size_t MAX_SAMPLES = 5000;
inline constexpr double      HISTORY_SECONDS = 10.0;

inline constexpr std::string_view LOG_DIR =
    R"(C:\Users\user\Desktop\Research\Haptic-Robot-Learning\2-data-receiver-from-ubuntu\log)";

}
