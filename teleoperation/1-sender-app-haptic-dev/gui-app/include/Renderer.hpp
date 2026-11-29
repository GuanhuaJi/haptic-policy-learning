#pragma once

#include <array>
#include <cstddef>
#include <deque>
#include <optional>
#include <string>
#include <vector>

#include "Trajectory.hpp"

/* Snapshot of the most recent UDP RX (target stream from Ubuntu) used for
   HUD display only. Populated by Application from UdpReceiver. */
struct UdpRxStatus
{
    bool everReceived = false;
    bool fresh = false;
    double t = 0.0;
    double x_mm = 0.0;
    double y_mm = 0.0;
    double z_mm = 0.0;
    double roll_deg = 0.0;
    int valid = 0;
    double Fx = 0.0;
    double Fy = 0.0;
    double Fz = 0.0;
    double Tx = 0.0;
    double Ty = 0.0;
    double Tz = 0.0;
};

class Renderer
{
public:
    void init();
    void resize(int width, int height);
    void display(double now,
                 std::optional<std::array<float, 3>> head,
                 std::array<float, 3> velocity,
                 std::array<float, 3> gimbal,
                 const std::array<double, 16> &transform,
                 const std::array<double, 3> &eulerXYZ,
                 double udpYawDeg,
                 const std::vector<TrajectoryPoint> &trail,
                 std::array<double, 3> commandedForce,
                 bool forceEnabled,
                 double forceStep,
                 std::array<double, 3> attractTarget,
                 double attractK,
                 bool pullMode,
                 std::array<double, 3> relayForce,
                 bool baseFrameCompEnabled,
                 const UdpRxStatus &rx,
                 bool valid);

    void cameraReset() noexcept;
    void cameraDragStart(int x, int y) noexcept;
    void cameraDrag(int x, int y) noexcept;
    void cameraZoom(int delta) noexcept;
    void toggleGrid() noexcept;

private:
    void applyClearColor() const;
    void applyCamera() const;
    void drawGrid() const;
    void drawAxes() const;
    void drawTrail(double now, const std::vector<TrajectoryPoint> &trail) const;
    void drawHead(float x, float y, float z) const;
    void drawTarget(std::array<double, 3> target) const;
    void drawSpringLine(std::array<float, 3> head,
                        std::array<double, 3> target,
                        bool active) const;
    /* Force vector arrow rooted at the pen head. Length = |F| * scale (mm),
       color ramps green->yellow->red as |F| approaches the 3 N cap. */
    void drawForceArrow(std::array<float, 3> head,
                        std::array<double, 3> force) const;
    void drawAxisLabels() const;
    void drawHud(double now,
                 std::optional<std::array<float, 3>> head,
                 std::array<float, 3> velocity,
                 std::array<float, 3> gimbal,
                 const std::array<double, 16> &transform,
                 const std::array<double, 3> &eulerXYZ,
                 double udpYawDeg,
                 std::array<double, 3> commandedForce,
                 bool forceEnabled,
                 double forceStep,
                 std::array<double, 3> attractTarget,
                 double attractK,
                 double attractDistance,
                 bool pullMode,
                 std::array<double, 3> relayForce,
                 bool baseFrameCompEnabled,
                 const UdpRxStatus &rx,
                 bool valid) const;
    void drawText2D(int x, int y, const std::string &text,
                    float r, float g, float b, float a) const;
    /* Strip-chart panel on the right side that visualises the most recent
       haptic relay forces. Lets the operator eyeball the LPF and deadband
       output going to the device in real time. */
    void drawForceMagnitudeCharts(std::array<double, 3> relayForce,
                                  const UdpRxStatus &rx,
                                  bool forceFlowing) const;

    int mViewportW = 1280;
    int mViewportH = 800;

    /* Ring-ish buffers of recent force magnitudes. Pushed once per display()
       call -- window is roughly the last `kForceHistorySize / 60` seconds at the
       60 Hz redraw cadence. */
    static constexpr std::size_t kForceHistorySize = 240;
    std::deque<float> mRobotForceMagHistory;
    std::deque<float> mRelayForceMagHistory;

    float mCamYaw = 35.0f;
    float mCamPitch = 22.0f;
    float mCamDistance = 380.0f;

    bool mDragging = false;
    int mDragLastX = 0;
    int mDragLastY = 0;

    bool mShowGrid = true;
};
