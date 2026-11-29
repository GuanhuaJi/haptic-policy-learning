#include "Application.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>

#include <GL/glut.h>

namespace
{
    constexpr int kTimerIntervalMs = 16; /* ~60 Hz UI sampling */
    constexpr std::size_t kTrajectoryCapacity = 1200;
    constexpr double kMinForceStep = 0.01;
    constexpr double kMaxForceStep = 1.0;
    /* Per-axis hard deadband on the haptic-frame relay force (newtons),
       applied AFTER bias subtraction, FANUC->haptic remap, and gain. This is
       the only deadband on the F/T relay path -- there is no upstream
       FANUC-side deadband, so this constant controls the noise floor the
       operator can feel. Set to 0 to disable entirely. */
    constexpr double kHapticRelayDeadbandN = 0.0;
    /* Soft saturation for robot F/T relay feedback. Small relay forces remain
       close to linear, while hard-contact spikes are compressed smoothly:
           F_out = Fmax * F_linear / (Fmax + F_linear)
       Direction is preserved; only the magnitude is compressed. */
    constexpr double kRelaySoftCapN = 2;
    /* Limit only increases in relay-force magnitude. Decreases are immediate
       so the haptic feedback releases without feeling sticky. */
    constexpr double kRelayMagRiseRateNPerS = 8.0;
    constexpr double kRelayMagLimitMaxDtS = 0.05;
    /* How long after a key-up we wait before declaring the pedal really released.
       Long enough to bridge the OS key-repeat gap and any tap-mode chatter from
       the foot pedal driver; short enough that real releases feel snappy. */
    constexpr auto kPedalReleaseDebounce = std::chrono::milliseconds(120);

    /* Intrinsic Euler XYZ extraction from a column-major 4x4 transform
       (HD_CURRENT_TRANSFORM layout: m[col*4 + row]):
         R = Rx(rx) * Ry(ry) * Rz(rz)
       so R[0][2] = sin(ry), R[0][0] = cos(ry)cos(rz), R[0][1] = -cos(ry)sin(rz),
       R[1][2] = -sin(rx)cos(ry), R[2][2] = cos(rx)cos(ry).
       Gimbal lock (|cos(ry)| ~ 0): rz pinned to 0; rx absorbs the residual. */
    void intrinsicEulerXYZ(const std::array<double, 16> &m,
                           double &rx, double &ry, double &rz)
    {
        double sin_ry = m[8]; /* R[0][2] */
        if (sin_ry >  1.0) sin_ry =  1.0;
        if (sin_ry < -1.0) sin_ry = -1.0;
        ry = std::asin(sin_ry);
        double cos_ry = std::cos(ry);
        if (std::fabs(cos_ry) > 1e-6)
        {
            rx = std::atan2(-m[9], m[10]); /* atan2(-R[1][2], R[2][2]) */
            rz = std::atan2(-m[4], m[0]);  /* atan2(-R[0][1], R[0][0]) */
        }
        else
        {
            rz = 0.0;
            if (sin_ry > 0.0)
            {
                rx = std::atan2(m[1], m[5]);
            }
            else
            {
                rx = std::atan2(-m[1], m[5]);
            }
        }
    }

    double wrapAngleRad(double angle)
    {
        constexpr double kPi = 3.14159265358979323846;
        constexpr double kTwoPi = 2.0 * kPi;
        while (angle > kPi) angle -= kTwoPi;
        while (angle < -kPi) angle += kTwoPi;
        return angle;
    }

    std::array<double, 3> rotateZDeg(std::array<double, 3> v, double deg)
    {
        constexpr double kDegToRad = 0.017453292519943295; /* pi / 180 */
        double a = deg * kDegToRad;
        double c = std::cos(a);
        double s = std::sin(a);
        return {c * v[0] - s * v[1],
                s * v[0] + c * v[1],
                v[2]};
    }

    std::int64_t wallTimeNs()
    {
        using namespace std::chrono;
        return duration_cast<nanoseconds>(
                   system_clock::now().time_since_epoch())
            .count();
    }
}

Application *Application::sInstance = nullptr;

Application::Application(int argc, char **argv)
    : mArgs(argc, argv),
      mTrajectory(kTrajectoryCapacity)
{
    if (sInstance != nullptr)
    {
        throw std::runtime_error("Application is a singleton");
    }
    sInstance = this;
}

Application::~Application()
{
    if (mEpisodeRecording)
    {
        stopEpisodeRecording(wallTimeNs(), "app_close");
    }
    mRecorderControlRx.close();

    mDevice.close();
    sInstance = nullptr;
}

int Application::run()
{
    if (!mDevice.open(mArgs.deviceName()))
    {
        std::fprintf(stderr, "Could not open the haptic device.\n");
        return 1;
    }

    mDevice.setAttractTarget(mAttractTarget[0], mAttractTarget[1], mAttractTarget[2]);
    mDevice.setAttractGains(mAttractK, mAttractC);
    pushGates();

    if (mArgs.udpEnabled())
    {
        mUdp.open(mArgs.udpHost(), mArgs.udpPort());
    }

    if (mArgs.targetRxEnabled())
    {
        mTargetRx.open(mArgs.targetBindIp(), mArgs.targetPort());
    }

    if (mArgs.recorderControlEnabled())
    {
        mRecorderControlRx.open(mArgs.recorderControlBindIp(),
                                mArgs.recorderControlPort());
    }

    int dummyArgc = 1;
    char dummyName[] = "haptic-trajectory";
    char *dummyArgv[] = {dummyName, nullptr};
    glutInit(&dummyArgc, dummyArgv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA | GLUT_DEPTH | GLUT_MULTISAMPLE);
    glutInitWindowSize(1280, 800);
    glutCreateWindow("Haptic Trajectory");

    mRenderer.init();

    glutDisplayFunc(displayThunk);
    glutReshapeFunc(reshapeThunk);
    glutMouseFunc(mouseThunk);
    glutMotionFunc(motionThunk);
    glutKeyboardFunc(keyboardThunk);
    glutKeyboardUpFunc(keyboardUpThunk);
    glutSpecialFunc(specialThunk);
    /* Suppress OS key-repeat: while the foot pedal (S key) is held we want a
       single press event and a single release event, not a stream of presses
       that would re-fire the origin reset every ~30 ms. */
    glutIgnoreKeyRepeat(1);
    glutTimerFunc(kTimerIntervalMs, timerThunk, 0);

    glutMainLoop();
    return 0;
}

void Application::processRecorderControl()
{
    DatasetControlReceiver::Command command;
    while (mRecorderControlRx.pop(command))
    {
        if (command.type == DatasetControlReceiver::Command::Type::Start)
        {
            startEpisodeRecording(command);
        }
        else
        {
            stopEpisodeRecording(command.wallNs, "stop");
        }
    }
}

void Application::startEpisodeRecording(const DatasetControlReceiver::Command &command)
{
    if (mEpisodeRecording)
    {
        stopEpisodeRecording(command.wallNs, "restart");
    }

    std::filesystem::path episodeDir(command.episodeDir);
    std::error_code ec;
    std::filesystem::create_directories(episodeDir, ec);
    if (ec)
    {
        std::fprintf(stderr, "Dataset episode: could not create %s: %s\n",
                     command.episodeDir.c_str(), ec.message().c_str());
        return;
    }

    mEpisodeRobotFile = std::fopen((episodeDir / "robot_haptic.csv").string().c_str(), "wb");
    mEpisodeForceFile = std::fopen((episodeDir / "force_haptic.csv").string().c_str(), "wb");
    mEpisodeEventsFile = std::fopen((episodeDir / "haptic_events.csv").string().c_str(), "wb");
    if (mEpisodeRobotFile == nullptr ||
        mEpisodeForceFile == nullptr ||
        mEpisodeEventsFile == nullptr)
    {
        std::fprintf(stderr, "Dataset episode: could not open haptic CSV files in %s\n",
                     command.episodeDir.c_str());
        closeEpisodeFiles();
        return;
    }

    mEpisodeId = command.episodeId;
    mEpisodeDir = command.episodeDir;

    std::fprintf(mEpisodeEventsFile, "t_wall_ns,event,episode_id\n");
    std::fprintf(mEpisodeEventsFile, "%lld,start,%s\n",
                 static_cast<long long>(command.wallNs), mEpisodeId.c_str());
    std::fflush(mEpisodeEventsFile);

    std::fprintf(mEpisodeRobotFile,
                 "t_wall_ns,t_haptic,"
                 "head_x_mm,head_y_mm,head_z_mm,"
                 "vx_mm_s,vy_mm_s,vz_mm_s,"
                 "gimbal_yaw_rad,gimbal_pitch_rad,gimbal_roll_rad,"
                 "euler_rx_rad,euler_ry_rad,euler_rz_rad,"
                 "pedal_valid,force_enabled,pull_mode,relay_enabled,base_comp,"
                 "target_x_mm,target_y_mm,target_z_mm,attract_dist_mm,"
                 "robot_fresh,robot_t,robot_x_mm,robot_y_mm,robot_z_mm,"
                 "robot_roll_deg,robot_valid\n");
    std::fflush(mEpisodeRobotFile);

    std::fprintf(mEpisodeForceFile,
                 "t_wall_ns,t_haptic,"
                 "robot_raw_fx,robot_raw_fy,robot_raw_fz,robot_raw_mag,"
                 "robot_used_fx,robot_used_fy,robot_used_fz,robot_used_mag,"
                 "robot_delta_fx,robot_delta_fy,robot_delta_fz,robot_delta_mag,"
                 "relay_fx,relay_fy,relay_fz,relay_force_mag,"
                 "haptic_fx,haptic_fy,haptic_fz,haptic_applied_mag,"
                 "relay_out_ratio,pedal_valid,pull,relay,base_comp,robot_fresh\n");
    std::fflush(mEpisodeForceFile);

    mEpisodeRecording = true;
    std::fprintf(stderr, "Dataset episode started: %s\n", mEpisodeDir.c_str());
}

void Application::stopEpisodeRecording(std::int64_t wallNs, const char *eventName)
{
    if (!mEpisodeRecording)
    {
        return;
    }

    if (mEpisodeEventsFile != nullptr)
    {
        std::fprintf(mEpisodeEventsFile, "%lld,%s,%s\n",
                     static_cast<long long>(wallNs), eventName, mEpisodeId.c_str());
        std::fflush(mEpisodeEventsFile);
    }

    closeEpisodeFiles();
    std::fprintf(stderr, "Dataset episode stopped: %s\n", mEpisodeDir.c_str());
    mEpisodeRecording = false;
    mEpisodeId.clear();
    mEpisodeDir.clear();
}

void Application::closeEpisodeFiles()
{
    if (mEpisodeRobotFile != nullptr)
    {
        std::fflush(mEpisodeRobotFile);
        std::fclose(mEpisodeRobotFile);
        mEpisodeRobotFile = nullptr;
    }
    if (mEpisodeForceFile != nullptr)
    {
        std::fflush(mEpisodeForceFile);
        std::fclose(mEpisodeForceFile);
        mEpisodeForceFile = nullptr;
    }
    if (mEpisodeEventsFile != nullptr)
    {
        std::fflush(mEpisodeEventsFile);
        std::fclose(mEpisodeEventsFile);
        mEpisodeEventsFile = nullptr;
    }
}

void Application::onDisplay()
{
    UdpRxStatus rx;
    if (mTargetRx.isOpen() && mTargetRx.hasEverReceived())
    {
        UdpReceiver::Pose p = mTargetRx.latest();
        rx.everReceived = true;
        rx.fresh = mTargetRx.isFresh(std::chrono::milliseconds(500));
        rx.t = p.t;
        rx.x_mm = p.x_mm;
        rx.y_mm = p.y_mm;
        rx.z_mm = p.z_mm;
        rx.roll_deg = p.roll_deg;
        rx.valid = p.valid;
        rx.Fx = p.Fx;
        rx.Fy = p.Fy;
        rx.Fz = p.Fz;
        rx.Tx = p.Tx;
        rx.Ty = p.Ty;
        rx.Tz = p.Tz;
    }
    mRenderer.display(mNow, mHead, mVelocity, mGimbal, mTransform, mEulerXYZ,
                      mUdpYawDeg,
                      mTrajectory.view(),
                      mCmdForce, mForceEnabled, mForceStep,
                      mAttractTarget, mAttractK,
                      mHapticPullEnabled, mRelayForce,
                      mForceBaseFrameCompEnabled, rx, mValid);
    glutSwapBuffers();
}

void Application::onReshape(int w, int h)
{
    mRenderer.resize(w, h);
}

void Application::onTimer()
{
    processRecorderControl();

    if (mPedalReleasePending &&
        std::chrono::steady_clock::now() >= mPedalReleaseDeadline)
    {
        mValid = false;
        mPedalReleasePending = false;
        mYawOriginCaptured = false;
        mUdpYawDeg = 0.0;
        pushGates();
    }

    HapticSample s;
    if (mDevice.readLatest(s) && s.valid)
    {
        if (!mOriginCaptured)
        {
            mOriginX = s.x;
            mOriginY = s.y;
            mOriginZ = s.z;
            mOriginCaptured = true;
            mDevice.setOrigin(mOriginX, mOriginY, mOriginZ);
        }

        std::array<float, 3> head{
            static_cast<float>(s.x - mOriginX),
            static_cast<float>(s.y - mOriginY),
            static_cast<float>(s.z - mOriginZ),
        };
        mHead = head;
        mVelocity = {
            static_cast<float>(s.vx),
            static_cast<float>(s.vy),
            static_cast<float>(s.vz),
        };
        mGimbal = {
            static_cast<float>(s.yaw),
            static_cast<float>(s.pitch),
            static_cast<float>(s.roll),
        };
        for (std::size_t i = 0; i < mTransform.size(); ++i)
        {
            mTransform[i] = s.transform[i];
        }
        intrinsicEulerXYZ(mTransform, mEulerXYZ[0], mEulerXYZ[1], mEulerXYZ[2]);
        constexpr double kRadToDeg = 57.29577951308232; /* 180 / pi */
        if (mValid)
        {
            if (!mYawOriginCaptured)
            {
                mYawOriginRzRad = mEulerXYZ[2];
                mYawOriginCaptured = true;
            }
            double hapticYawDeltaDeg =
                wrapAngleRad(mEulerXYZ[2] - mYawOriginRzRad) * kRadToDeg;
            mUdpYawDeg = hapticYawDeltaDeg;
        }
        else
        {
            mUdpYawDeg = 0.0;
        }
        mNow = s.timestamp;
        mTrajectory.push(head[0], head[1], head[2],
                         static_cast<float>(s.roll), s.timestamp);

        /* Target = robot's displacement from its press-time reference R0,
           expressed in pen-origin-relative coordinates (mm). Both anchors
           are captured at the same fresh-press moment, so target = 0 at
           press and grows as the robot drifts away from R0. Until the
           first aligned press, fall back to (0,0,0) -- same behavior as
           before any RX was hooked up. */
        if (mAttractAligned && mTargetRx.isOpen() &&
            mTargetRx.isFresh(std::chrono::milliseconds(500)))
        {
            UdpReceiver::Pose p = mTargetRx.latest();
            /* Same FANUC -> Windows axis remap as the press-time R0 capture,
               so target = (rx_win - R0_win) is consistent. */
            double rxw_x = p.y_mm;
            double rxw_y = p.z_mm;
            double rxw_z = p.x_mm;
            mAttractTarget = {rxw_x - mRobotR0[0],
                              rxw_y - mRobotR0[1],
                              rxw_z - mRobotR0[2]};

            /* F/T relay: the sensor force arrives in gripper frame. The robot
               only rotates about base Z, so when enabled, rotate both the
               current sample and press-time bias into robot base frame using
               the negative accompanying roll angle before subtracting F0. Then remap
               FANUC/base -> haptic:
               (Win Fx = -FANUC Fy, Win Fy = -FANUC Fz, Win Fz = FANUC Fx),
               and scale into the haptic budget. FANUC Y and Z are sign-flipped
               so the operator's "push direction" intuition matches the haptic
               feedback direction. */
            std::array<double, 3> fNow{p.Fx, p.Fy, p.Fz};
            std::array<double, 3> fZero = mRobotF0;
            if (mForceBaseFrameCompEnabled)
            {
                fNow = rotateZDeg(fNow, -p.roll_deg);
                fZero = rotateZDeg(fZero, -mRobotF0RollDeg);
            }

            double dFx_fanuc = fNow[0] - fZero[0];
            double dFy_fanuc = fNow[1] - fZero[1];
            double dFz_fanuc = fNow[2] - fZero[2];
            double rfx_h = -dFy_fanuc * mForceRelayGain;
            double rfy_h = -dFz_fanuc * mForceRelayGain;
            double rfz_h =  dFx_fanuc * mForceRelayGain;
            double relayMagLinear = std::sqrt(rfx_h * rfx_h +
                                              rfy_h * rfy_h +
                                              rfz_h * rfz_h);
            if (relayMagLinear > 1e-9)
            {
                double relayMagSoft = kRelaySoftCapN * relayMagLinear /
                                      (kRelaySoftCapN + relayMagLinear);
                double relayScale = relayMagSoft / relayMagLinear;
                rfx_h *= relayScale;
                rfy_h *= relayScale;
                rfz_h *= relayScale;
            }
            /* Haptic-side per-axis deadband: anything below the threshold is
               snapped to exactly 0 so the operator never feels sub-threshold
               jitter from bias-subtraction residuals. */
            if (kHapticRelayDeadbandN > 0.0)
            {
                if (std::fabs(rfx_h) < kHapticRelayDeadbandN) rfx_h = 0.0;
                if (std::fabs(rfy_h) < kHapticRelayDeadbandN) rfy_h = 0.0;
                if (std::fabs(rfz_h) < kHapticRelayDeadbandN) rfz_h = 0.0;
            }

            double relayMagTarget = std::sqrt(rfx_h * rfx_h +
                                              rfy_h * rfy_h +
                                              rfz_h * rfz_h);
            double relayMagOut = relayMagTarget;
            auto relayLimitNow = std::chrono::steady_clock::now();
            if (relayMagTarget > mRelayLimitedMag)
            {
                double dt = 0.0;
                if (mLastRelayLimitTime.time_since_epoch().count() != 0)
                {
                    dt = std::chrono::duration<double>(relayLimitNow -
                                                       mLastRelayLimitTime).count();
                    dt = std::clamp(dt, 0.0, kRelayMagLimitMaxDtS);
                }
                double maxAllowedMag = mRelayLimitedMag +
                                       kRelayMagRiseRateNPerS * dt;
                relayMagOut = std::min(relayMagTarget, maxAllowedMag);
            }

            if (relayMagTarget > 1e-9)
            {
                double relayLimitScale = relayMagOut / relayMagTarget;
                rfx_h *= relayLimitScale;
                rfy_h *= relayLimitScale;
                rfz_h *= relayLimitScale;
            }
            mRelayLimitedMag = relayMagOut;
            mLastRelayLimitTime = relayLimitNow;

            mRelayForce = {rfx_h, rfy_h, rfz_h};
            mDevice.setRelayForce(rfx_h, rfy_h, rfz_h);
        }
        else
        {
            mAttractTarget = {0.0, 0.0, 0.0};
            mRelayForce = {0.0, 0.0, 0.0};
            mRelayLimitedMag = 0.0;
            mLastRelayLimitTime = {};
            mDevice.setRelayForce(0.0, 0.0, 0.0);
        }
        // std::fprintf(stderr,
        //              "haptic relay force [N]: fx=%+.3f fy=%+.3f fz=%+.3f\n",
        //              mRelayForce[0], mRelayForce[1], mRelayForce[2]);
        mDevice.setAttractTarget(mAttractTarget[0],
                                 mAttractTarget[1],
                                 mAttractTarget[2]);

        /* Yaw command shipped to Ubuntu = pedal-relative haptic intrinsic
           Euler Z (rz) delta, not raw HD_CURRENT_GIMBAL_ANGLES roll. Field
           position in the wire format is unchanged. */
        mUdp.sendSample(s.timestamp, head[0], head[1], head[2],
                        mUdpYawDeg, mValid);

        double robotRawMag = 0.0;
        double robotRawFx = 0.0;
        double robotRawFy = 0.0;
        double robotRawFz = 0.0;
        double robotUsedMag = 0.0;
        double robotUsedFx = 0.0;
        double robotUsedFy = 0.0;
        double robotUsedFz = 0.0;
        double robotDeltaMag = 0.0;
        double robotDeltaFx = 0.0;
        double robotDeltaFy = 0.0;
        double robotDeltaFz = 0.0;
        bool haveRobotForce = false;
        if (mTargetRx.isOpen() && mTargetRx.isFresh(std::chrono::milliseconds(500)))
        {
            UdpReceiver::Pose p = mTargetRx.latest();
            robotRawFx = p.Fx;
            robotRawFy = p.Fy;
            robotRawFz = p.Fz;
            std::array<double, 3> fNow{p.Fx, p.Fy, p.Fz};
            std::array<double, 3> fZero = mRobotF0;
            if (mForceBaseFrameCompEnabled)
            {
                fNow = rotateZDeg(fNow, -p.roll_deg);
                fZero = rotateZDeg(fZero, -mRobotF0RollDeg);
            }
            robotUsedFx = fNow[0];
            robotUsedFy = fNow[1];
            robotUsedFz = fNow[2];
            robotDeltaFx = fNow[0] - fZero[0];
            robotDeltaFy = fNow[1] - fZero[1];
            robotDeltaFz = fNow[2] - fZero[2];
            robotRawMag = std::sqrt(robotRawFx * robotRawFx +
                                    robotRawFy * robotRawFy +
                                    robotRawFz * robotRawFz);
            robotUsedMag = std::sqrt(robotUsedFx * robotUsedFx +
                                     robotUsedFy * robotUsedFy +
                                     robotUsedFz * robotUsedFz);
            robotDeltaMag = std::sqrt(robotDeltaFx * robotDeltaFx +
                                      robotDeltaFy * robotDeltaFy +
                                      robotDeltaFz * robotDeltaFz);
            haveRobotForce = true;
        }
        double relayFx = mRelayForce[0];
        double relayFy = mRelayForce[1];
        double relayFz = mRelayForce[2];
        double relayForceMag = std::sqrt(mRelayForce[0] * mRelayForce[0] +
                                         mRelayForce[1] * mRelayForce[1] +
                                         mRelayForce[2] * mRelayForce[2]);
        double hapticFx = s.fx_applied;
        double hapticFy = s.fy_applied;
        double hapticFz = s.fz_applied;
        double hapticForceMag = std::sqrt(s.fx_applied * s.fx_applied +
                                          s.fy_applied * s.fy_applied +
                                          s.fz_applied * s.fz_applied);

        double dx = mAttractTarget[0] - static_cast<double>(head[0]);
        double dy = mAttractTarget[1] - static_cast<double>(head[1]);
        double dz = mAttractTarget[2] - static_cast<double>(head[2]);
        double dist = std::sqrt(dx * dx + dy * dy + dz * dz);

        if (mEpisodeRecording &&
            mEpisodeRobotFile != nullptr &&
            mEpisodeForceFile != nullptr)
        {
            UdpReceiver::Pose robotPose;
            bool haveRobotPose = false;
            bool robotFresh = false;
            if (mTargetRx.isOpen() && mTargetRx.hasEverReceived())
            {
                robotPose = mTargetRx.latest();
                haveRobotPose = true;
                robotFresh = mTargetRx.isFresh(std::chrono::milliseconds(500));
            }

            std::int64_t rowWallNs = wallTimeNs();
            std::fprintf(mEpisodeRobotFile,
                         "%lld,%.6f,"
                         "%.4f,%.4f,%.4f,"
                         "%.3f,%.3f,%.3f,"
                         "%.6f,%.6f,%.6f,"
                         "%.6f,%.6f,%.6f,"
                         "%d,%d,%d,%d,%d,"
                         "%.4f,%.4f,%.4f,%.4f,"
                         "%d,%.6f,%.4f,%.4f,%.4f,%.4f,%d\n",
                         static_cast<long long>(rowWallNs), s.timestamp,
                         head[0], head[1], head[2],
                         mVelocity[0], mVelocity[1], mVelocity[2],
                         mGimbal[0], mGimbal[1], mGimbal[2],
                         mEulerXYZ[0], mEulerXYZ[1], mEulerXYZ[2],
                         mValid ? 1 : 0,
                         mForceEnabled ? 1 : 0,
                         mHapticPullEnabled ? 1 : 0,
                         mForceRelayEnabled ? 1 : 0,
                         mForceBaseFrameCompEnabled ? 1 : 0,
                         mAttractTarget[0], mAttractTarget[1], mAttractTarget[2], dist,
                         robotFresh ? 1 : 0,
                         haveRobotPose ? robotPose.t : 0.0,
                         haveRobotPose ? robotPose.x_mm : 0.0,
                         haveRobotPose ? robotPose.y_mm : 0.0,
                         haveRobotPose ? robotPose.z_mm : 0.0,
                         haveRobotPose ? robotPose.roll_deg : 0.0,
                         haveRobotPose ? robotPose.valid : 0);

            double relayOutRatio = (hapticForceMag > 1e-6)
                                       ? relayForceMag / hapticForceMag
                                       : 0.0;
            std::fprintf(mEpisodeForceFile,
                         "%lld,%.6f,"
                         "%.6f,%.6f,%.6f,%.6f,"
                         "%.6f,%.6f,%.6f,%.6f,"
                         "%.6f,%.6f,%.6f,%.6f,"
                         "%.6f,%.6f,%.6f,%.6f,"
                         "%.6f,%.6f,%.6f,%.6f,"
                         "%.6f,%d,%d,%d,%d,%d\n",
                         static_cast<long long>(rowWallNs), s.timestamp,
                         robotRawFx, robotRawFy, robotRawFz, robotRawMag,
                         robotUsedFx, robotUsedFy, robotUsedFz, robotUsedMag,
                         robotDeltaFx, robotDeltaFy, robotDeltaFz, robotDeltaMag,
                         relayFx, relayFy, relayFz, relayForceMag,
                         hapticFx, hapticFy, hapticFz, hapticForceMag,
                         relayOutRatio,
                         mValid ? 1 : 0,
                         mHapticPullEnabled ? 1 : 0,
                         mForceRelayEnabled ? 1 : 0,
                         mForceBaseFrameCompEnabled ? 1 : 0,
                         haveRobotForce ? 1 : 0);
        }

    }

    glutPostRedisplay();
    glutTimerFunc(kTimerIntervalMs, timerThunk, 0);
}

void Application::onMouse(int button, int state, int x, int y)
{
    if (button == GLUT_LEFT_BUTTON && state == GLUT_DOWN)
    {
        mRenderer.cameraDragStart(x, y);
    }
    if (button == 3 && state == GLUT_DOWN) mRenderer.cameraZoom(+1);
    if (button == 4 && state == GLUT_DOWN) mRenderer.cameraZoom(-1);
}

void Application::onMotion(int x, int y)
{
    mRenderer.cameraDrag(x, y);
}

void Application::onKeyboard(unsigned char key)
{
    switch (key)
    {
    case 'q':
    case 'Q':
    case 27:
        std::exit(0);
    case 'r':
    case 'R':
        mRenderer.cameraReset();
        break;
    case 'g':
    case 'G':
        mRenderer.toggleGrid();
        break;
    case ' ':
        mTrajectory.clear();
        mOriginCaptured = false;
        mYawOriginCaptured = false;
        mUdpYawDeg = 0.0;
        mHead.reset();
        break;
    case 's':
    case 'S':
    {
        /* Foot pedal press (also reachable from the S key on the keyboard).
           Re-zero only on the *transition* from released to pressed; subsequent
           DOWN events from key auto-repeat / pedal tap-mode chatter just refresh
           the held state and cancel a pending release. */
        bool freshPress = !mValid && !mPedalReleasePending;
        if (freshPress)
        {
            mTrajectory.clear();
            mOriginCaptured = false;
            mYawOriginCaptured = false;
            mUdpYawDeg = 0.0;
            mHead.reset();
            mRelayLimitedMag = 0.0;
            mLastRelayLimitTime = {};
            /* Lock the robot reference at this instant. Combined with the
               origin re-zero above (pen rel-pos = 0 immediately), this makes
               target = rx - R0 = 0 at press, so no force is felt at the
               moment of pressing. */
            if (mTargetRx.isOpen() && mTargetRx.hasEverReceived())
            {
                UdpReceiver::Pose p = mTargetRx.latest();
                /* RX arrives in FANUC frame. Apply the inverse of the Ubuntu
                   Windows->FANUC remap so R0 is stored in the haptic (Windows)
                   frame, matching the pen's coordinate system:
                     Win X = FANUC Y, Win Y = FANUC Z, Win Z = FANUC X. */
                mRobotR0 = {p.y_mm, p.z_mm, p.x_mm};
                /* F0 is kept in raw gripper frame together with the press-time
                   Z roll; optional gripper->base conversion happens per tick
                   when computing the haptic relay force. */
                mRobotF0 = {p.Fx, p.Fy, p.Fz};
                mRobotF0RollDeg = p.roll_deg;
                mAttractAligned = true;
            }
            else
            {
                /* No robot stream yet -- spring still works toward the haptic
                   origin (target stays at (0,0,0) until alignment is possible). */
                mAttractAligned = false;
            }
        }
        mValid = true;
        mPedalReleasePending = false;
        pushGates();
        break;
    }
    case 'f':
    case 'F':
        mForceEnabled = !mForceEnabled;
        mDevice.setForceOutputEnabled(mForceEnabled);
        break;
    case '0':
        mCmdForce = {0.0, 0.0, 0.0};
        pushForceToDevice();
        break;
    case '[':
        mForceStep = std::max(kMinForceStep, mForceStep * 0.5);
        break;
    case ']':
        mForceStep = std::min(kMaxForceStep, mForceStep * 2.0);
        break;
    case 't':
    case 'T':
        /* Safety: pull-mode toggling is allowed only while the pedal is held
           (valid=1). Pressing T with the pedal up is silently ignored so the
           operator cannot flip the haptic state while disengaged. */
        if (mValid)
        {
            mHapticPullEnabled = !mHapticPullEnabled;
            pushGates();
            std::fprintf(stderr, "spring pull: %s\n",
                         mHapticPullEnabled ? "ON" : "OFF");
        }
        break;
    case 'y':
    case 'Y':
        /* Same pedal-held safety as T. Toggles the F/T relay independently
           of the spring, so the operator can run "contact feedback only"
           (spring off, relay on) for experiments where distance-based pull
           would interfere. */
        if (mValid)
        {
            mForceRelayEnabled = !mForceRelayEnabled;
            pushGates();
            std::fprintf(stderr, "F/T relay: %s\n",
                         mForceRelayEnabled ? "ON" : "OFF");
        }
        break;
    case 'b':
    case 'B':
        /* Same pedal-held safety as T/Y. Converts the robot-sent gripper-frame
           F/T sample into robot base frame using the received Z-axis roll
           before remapping it to the haptic device. */
        if (mValid)
        {
            mForceBaseFrameCompEnabled = !mForceBaseFrameCompEnabled;
            std::fprintf(stderr, "gripper->base force compensation: %s\n",
                         mForceBaseFrameCompEnabled ? "ON" : "OFF");
        }
        break;
    case 'p':
    case 'P':
    {
        bool on = !mTargetRx.isLpfEnabled();
        mTargetRx.setLpfEnabled(on);
        std::fprintf(stderr, "F/T LPF: %s\n", on ? "ON" : "OFF");
        break;
    }
    default:
        break;
    }
}

void Application::onKeyboardUp(unsigned char key)
{
    if (key == 's' || key == 'S')
    {
        /* Defer the actual valid=0 transition: a follow-up DOWN within the
           debounce window cancels this and we stay valid=true. The decay
           itself happens in onTimer once the deadline passes with no DOWN. */
        if (mValid)
        {
            mPedalReleasePending = true;
            mPedalReleaseDeadline =
                std::chrono::steady_clock::now() + kPedalReleaseDebounce;
        }
    }
}

void Application::onSpecial(int key)
{
    switch (key)
    {
    case GLUT_KEY_UP:        mCmdForce[1] += mForceStep; break;
    case GLUT_KEY_DOWN:      mCmdForce[1] -= mForceStep; break;
    case GLUT_KEY_RIGHT:     mCmdForce[0] += mForceStep; break;
    case GLUT_KEY_LEFT:      mCmdForce[0] -= mForceStep; break;
    case GLUT_KEY_PAGE_UP:   mCmdForce[2] += mForceStep; break;
    case GLUT_KEY_PAGE_DOWN: mCmdForce[2] -= mForceStep; break;
    default: return;
    }
    clipForceMagnitude();
    pushForceToDevice();
}

void Application::clipForceMagnitude()
{
    double mag = std::sqrt(mCmdForce[0] * mCmdForce[0] +
                           mCmdForce[1] * mCmdForce[1] +
                           mCmdForce[2] * mCmdForce[2]);
    if (mag > HapticDevice::kMaxForceN)
    {
        double s = HapticDevice::kMaxForceN / mag;
        mCmdForce[0] *= s;
        mCmdForce[1] *= s;
        mCmdForce[2] *= s;
    }
}

void Application::pushForceToDevice()
{
    mDevice.setCommandedForce(mCmdForce[0], mCmdForce[1], mCmdForce[2]);
}

void Application::pushGates()
{
    mDevice.setAttractEnabled(mValid && mHapticPullEnabled);
    mDevice.setRelayEnabled(mValid && mForceRelayEnabled);
}

void Application::displayThunk() { sInstance->onDisplay(); }
void Application::reshapeThunk(int w, int h) { sInstance->onReshape(w, h); }
void Application::timerThunk(int /*v*/) { sInstance->onTimer(); }
void Application::mouseThunk(int b, int s, int x, int y) { sInstance->onMouse(b, s, x, y); }
void Application::motionThunk(int x, int y) { sInstance->onMotion(x, y); }
void Application::keyboardThunk(unsigned char k, int /*x*/, int /*y*/) { sInstance->onKeyboard(k); }
void Application::keyboardUpThunk(unsigned char k, int /*x*/, int /*y*/) { sInstance->onKeyboardUp(k); }
void Application::specialThunk(int k, int /*x*/, int /*y*/) { sInstance->onSpecial(k); }
