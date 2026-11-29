#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>

#include "Args.hpp"
#include "DatasetControlReceiver.hpp"
#include "HapticDevice.hpp"
#include "Renderer.hpp"
#include "Trajectory.hpp"
#include "UdpReceiver.hpp"
#include "UdpSender.hpp"

class Application
{
public:
    Application(int argc, char **argv);
    ~Application();

    Application(const Application &) = delete;
    Application &operator=(const Application &) = delete;

    int run();

    /* GLUT C-callback bridges. They forward into the singleton instance. */
    static void displayThunk();
    static void reshapeThunk(int w, int h);
    static void timerThunk(int v);
    static void mouseThunk(int button, int state, int x, int y);
    static void motionThunk(int x, int y);
    static void keyboardThunk(unsigned char key, int x, int y);
    static void keyboardUpThunk(unsigned char key, int x, int y);
    static void specialThunk(int key, int x, int y);

private:
    static Application *sInstance;

    void onDisplay();
    void onReshape(int w, int h);
    void onTimer();
    void onMouse(int button, int state, int x, int y);
    void onMotion(int x, int y);
    void onKeyboard(unsigned char key);
    void onKeyboardUp(unsigned char key);
    void onSpecial(int key);

    void clipForceMagnitude();
    void pushForceToDevice();
    void processRecorderControl();
    void startEpisodeRecording(const DatasetControlReceiver::Command &command);
    void stopEpisodeRecording(std::int64_t wallNs, const char *eventName);
    void closeEpisodeFiles();
    /* Both haptic feedback paths (distance-based attractor and external F/T
       relay) are independently gated by (their own toggle) AND (pedal pressed
       = valid). Call this whenever any of those inputs changes; it pushes
       both gates so callers don't have to remember which one moved. */
    void pushGates();

    Args mArgs;
    HapticDevice mDevice;
    Trajectory mTrajectory;
    Renderer mRenderer;
    UdpSender mUdp;
    UdpReceiver mTargetRx;
    DatasetControlReceiver mRecorderControlRx;

    bool mOriginCaptured = false;
    double mOriginX = 0.0;
    double mOriginY = 0.0;
    double mOriginZ = 0.0;
    bool mYawOriginCaptured = false;
    double mYawOriginRzRad = 0.0;
    double mUdpYawDeg = 0.0;

    std::optional<std::array<float, 3>> mHead;
    std::array<float, 3> mVelocity{0.0f, 0.0f, 0.0f};
    /* {yaw, pitch, roll} radians, from HD_CURRENT_GIMBAL_ANGLES. */
    std::array<float, 3> mGimbal{0.0f, 0.0f, 0.0f};
    /* Column-major 4x4 from HD_CURRENT_TRANSFORM. Used for the rotation
       matrix HUD readout (debug aid). */
    std::array<double, 16> mTransform{
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    };
    /* Intrinsic Euler XYZ (radians) extracted from mTransform per tick:
         R = Rx(rx) * Ry(ry) * Rz(rz)
       Stored as {rx, ry, rz}. The UDP yaw command is the pedal-relative
       haptic yaw delta, replacing the older raw HD_CURRENT_GIMBAL_ANGLES roll
       source. Recomputed at UI rate from the latest transform. */
    std::array<double, 3> mEulerXYZ{0.0, 0.0, 0.0};
    double mNow = 0.0;

    std::array<double, 3> mCmdForce{0.0, 0.0, 0.0};
    bool mForceEnabled = false;
    double mForceStep = 0.2;

    /* 3D spring attractor. Target is in origin-relative coordinates (mm), so
       (0,0,0) means "pull toward the haptic device's initial position". The
       attractor mechanism is always running (target tracking, visualization,
       UDP RX); only the force output is gated by pull mode and the pedal. */
    std::array<double, 3> mAttractTarget{0.0, 0.0, 0.0};
    double mAttractK = 0.005; //Bm
    double mAttractC = 0.003;

    /* "Haptic pull" mode toggled by T. When false, the spring force is
       suppressed regardless of pedal state -- target visualization and UDP
       RX still update so the operator can record gestures with no force
       feedback (control condition for experiments). */
    bool mHapticPullEnabled = false;

    /* Alignment captured on every valid 0->1 (fresh pedal press): the haptic
       origin is re-zeroed (existing behavior, so pen rel-pos = 0 at press)
       and the robot's RX position at that instant is stored as the robot
       reference R0. From then on the target is computed as
           target_rel_pen_origin = rx_current - mRobotR0
       so at press both points coincide (target = 0 = pen origin) and as the
       robot moves the target tracks the robot's displacement from R0 -- the
       pen feels a pull whenever it lags behind that motion. */
    bool mAttractAligned = false;
    std::array<double, 3> mRobotR0{0.0, 0.0, 0.0};

    /* External F/T relay: the robot F/T from UDP RX arrives in gripper frame.
       When enabled it is rotated about robot Z by roll_deg into robot base frame
       before the existing base->haptic axis remap and mForceRelayGain scaling.
       The base compensation is toggled by B and now defaults OFF -- the sender
       (Ubuntu --force-world) is expected to deliver world-frame force, so we
       apply only the fixed remap unless B re-enables the yaw rotation. The relay itself
       is independently gated from the attractor by mForceRelayEnabled
       (toggle: Y) so contact-force feedback can flow even when the
       distance-based spring is off. F0 is captured at every fresh pedal press
       to subtract the sensor's resting bias / gravity load, so the operator
       only feels deviations from the press-time wrench. */
    std::array<double, 3> mRobotF0{0.0, 0.0, 0.0};
    double mRobotF0RollDeg = 0.0;
    double mForceRelayGain = 0.75; //Bft
    bool mForceRelayEnabled = true;
    bool mForceBaseFrameCompEnabled = false;
    /* The most recently computed relay force in haptic frame (newtons),
       cached for the HUD/visualization. This is the *intended* value before
       the pedal+toggle gating; the actually-applied force is zero when gated
       off, but the operator should still be able to read what would be
       felt next press. */
    std::array<double, 3> mRelayForce{0.0, 0.0, 0.0};
    double mRelayLimitedMag = 0.0;
    std::chrono::steady_clock::time_point mLastRelayLimitTime{};

    /* True while the operator's foot pedal (mapped to the S key) is held down.
       UDP samples carry this as the trailing "valid" field so the receiver
       knows which samples are part of an active gesture.

       The pedal generates rapid alternating DOWN/UP events on Windows (either
       OS key auto-repeat or pedal-driver tap mode). To collapse those to a
       single press-and-hold, we treat key-up as a deferred release: a UP arms
       a release deadline; if a fresh DOWN arrives before the deadline expires
       in the timer tick, the release is cancelled and we stay valid=true. */
    bool mValid = false;
    bool mPedalReleasePending = false;
    std::chrono::steady_clock::time_point mPedalReleaseDeadline{};

    bool mEpisodeRecording = false;
    std::string mEpisodeId;
    std::string mEpisodeDir;
    std::FILE *mEpisodeRobotFile = nullptr;
    std::FILE *mEpisodeForceFile = nullptr;
    std::FILE *mEpisodeEventsFile = nullptr;
};
