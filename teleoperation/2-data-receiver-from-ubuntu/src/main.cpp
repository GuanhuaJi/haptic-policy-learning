#include <array>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include <GLFW/glfw3.h>

#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>
#include <implot.h>
#include <implot3d.h>

#include "config.hpp"
#include "sample_buffer.hpp"
#include "udp_receiver.hpp"

namespace fs = std::filesystem;

static std::string make_log_filename() {
    auto now = std::chrono::system_clock::now();
    auto t   = std::chrono::system_clock::to_time_t(now);
    std::tm tm{};
#ifdef _WIN32
    localtime_s(&tm, &t);
#else
    localtime_r(&t, &tm);
#endif
    char buf[64];
    std::strftime(buf, sizeof(buf), "udp_values_%Y%m%d%H%M%S.jsonl", &tm);
    return buf;
}

static void glfw_error_callback(int err, const char* desc) {
    std::cerr << "GLFW error " << err << ": " << desc << "\n";
}

int main() {
    fs::path log_dir(cfg::LOG_DIR);
    fs::create_directories(log_dir);
    fs::path log_path = log_dir / make_log_filename();

    SampleBuffer buffer;
    UdpReceiver  receiver(buffer, log_path);
    receiver.start();

    glfwSetErrorCallback(glfw_error_callback);
    if (!glfwInit()) return 1;

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);

    GLFWwindow* window = glfwCreateWindow(1600, 900,
        "UDP Real-time Plot (port 57700)", nullptr, nullptr);
    if (!window) { glfwTerminate(); return 1; }
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImPlot::CreateContext();
    ImPlot3D::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    ImGui::StyleColorsDark();
    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init("#version 330");

    std::vector<double> times;
    std::array<std::vector<double>, cfg::VALUE_COUNT> channels;

    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();

        buffer.snapshot(times, channels);

        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(io.DisplaySize);
        ImGui::Begin("Plots", nullptr,
            ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
            ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoCollapse |
            ImGuiWindowFlags_NoBringToFrontOnFocus);

        if (times.empty()) {
            ImGui::Text("Waiting for UDP packets on port %u ...",
                        (unsigned)cfg::LISTEN_PORT);
        } else {
            const double t_max = times.back();
            const double t_min = (t_max > cfg::HISTORY_SECONDS)
                                     ? t_max - cfg::HISTORY_SECONDS : 0.0;

            const ImVec2 avail = ImGui::GetContentRegionAvail();
            const float  left_w  = avail.x * 0.70f;
            const float  right_w = avail.x - left_w - 8.0f;

            ImGui::BeginChild("##grid", ImVec2(left_w, avail.y), false);
            if (ImPlot::BeginSubplots("##udp",
                    (int)cfg::ROWS, (int)cfg::COLS,
                    ImVec2(-1, -1),
                    ImPlotSubplotFlags_LinkAllX))
            {
                for (int r = 0; r < (int)cfg::ROWS; ++r) {
                    for (int c = 0; c < (int)cfg::COLS; ++c) {
                        const int idx = r * (int)cfg::COLS + c;
                        char title[32];
                        std::snprintf(title, sizeof(title),
                                      "[%d,%d] idx=%d", r, c, idx);
                        if (ImPlot::BeginPlot(title, ImVec2(-1, -1),
                                              ImPlotFlags_NoLegend)) {
                            ImPlot::SetupAxisLimits(ImAxis_X1, t_min, t_max,
                                                    ImGuiCond_Always);
                            ImPlot::SetupAxis(ImAxis_Y1, nullptr,
                                              ImPlotAxisFlags_AutoFit);
                            ImPlot::PlotLine("v",
                                             times.data(),
                                             channels[idx].data(),
                                             (int)times.size());
                            ImPlot::EndPlot();
                        }
                    }
                }
                ImPlot::EndSubplots();
            }
            ImGui::EndChild();

            ImGui::SameLine();

            ImGui::BeginChild("##traj", ImVec2(right_w, avail.y), false);
            if (ImPlot3D::BeginPlot("XYZ trajectory", ImVec2(-1, -1))) {
                ImPlot3D::SetupAxes("x", "y", "z");
                ImPlot3D::PlotLine("pos",
                                   channels[0].data(),
                                   channels[1].data(),
                                   channels[2].data(),
                                   (int)times.size());
                if (!channels[0].empty()) {
                    const double last_x = channels[0].back();
                    const double last_y = channels[1].back();
                    const double last_z = channels[2].back();
                    ImPlot3D::PlotScatter("now",
                                          &last_x, &last_y, &last_z, 1);
                }
                ImPlot3D::EndPlot();
            }
            ImGui::EndChild();
        }

        ImGui::End();

        ImGui::Render();
        int w, h;
        glfwGetFramebufferSize(window, &w, &h);
        glViewport(0, 0, w, h);
        glClearColor(0.10f, 0.10f, 0.10f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        glfwSwapBuffers(window);
    }

    receiver.stop();

    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImPlot3D::DestroyContext();
    ImPlot::DestroyContext();
    ImGui::DestroyContext();

    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}
