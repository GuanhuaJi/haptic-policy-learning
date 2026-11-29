#include "HapticDevice.hpp"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>

#if defined(_WIN32)
#include <windows.h>
#endif

#include <HDU/hduError.h>

namespace
{
    struct ServoSample
    {
        double position[3] = {0.0, 0.0, 0.0};
        double velocity[3] = {0.0, 0.0, 0.0};
        double force[3]    = {0.0, 0.0, 0.0};
        double yaw = 0.0;
        double pitch = 0.0;
        double roll = 0.0;
        double transform[16] = {
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        };
        double timestamp = 0.0;
        HDErrorInfo error{};
        bool valid = false;
    };

    ServoSample g_servo_sample;

    std::atomic<double> g_cmd_force_x{0.0};
    std::atomic<double> g_cmd_force_y{0.0};
    std::atomic<double> g_cmd_force_z{0.0};
    std::atomic<bool>   g_force_enabled{false};

    std::atomic<bool>   g_attract_enabled{false};
    std::atomic<double> g_attract_target_x{0.0};   /* mm, relative to origin */
    std::atomic<double> g_attract_target_y{0.0};
    std::atomic<double> g_attract_target_z{0.0};
    std::atomic<double> g_attract_k{0.05};         /* N / mm                 */
    std::atomic<double> g_attract_c{0.003};        /* N * s / mm             */

    std::atomic<double> g_relay_fx{0.0};           /* N, haptic frame        */
    std::atomic<double> g_relay_fy{0.0};
    std::atomic<double> g_relay_fz{0.0};
    std::atomic<bool>   g_relay_enabled{false};

    std::atomic<double> g_origin_x{0.0};
    std::atomic<double> g_origin_y{0.0};
    std::atomic<double> g_origin_z{0.0};
    std::atomic<bool>   g_origin_set{false};

#if defined(_WIN32)
    LARGE_INTEGER g_perf_freq;
    LARGE_INTEGER g_perf_start;
#endif

    double monotonic_seconds()
    {
#if defined(_WIN32)
        LARGE_INTEGER now;
        QueryPerformanceCounter(&now);
        return static_cast<double>(now.QuadPart - g_perf_start.QuadPart) /
               static_cast<double>(g_perf_freq.QuadPart);
#else
        return 0.0;
#endif
    }

    HDCallbackCode HDCALLBACK servo_cb(void * /*userData*/)
    {
        HHD hHD = hdGetCurrentDevice();
        HDdouble pos[3];
        HDdouble vel[3];
        HDdouble gimbal[3] = {0.0, 0.0, 0.0};
        HDdouble xform[16] = {
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        };

        bool manual_en  = g_force_enabled.load(std::memory_order_relaxed);
        bool attract_en = g_attract_enabled.load(std::memory_order_relaxed) &&
                          g_origin_set.load(std::memory_order_relaxed);
        bool relay_en   = g_relay_enabled.load(std::memory_order_relaxed);

        hdBeginFrame(hHD);
        hdGetDoublev(HD_CURRENT_POSITION, pos);
        hdGetDoublev(HD_CURRENT_VELOCITY, vel);
        hdGetDoublev(HD_CURRENT_GIMBAL_ANGLES, gimbal);
        hdGetDoublev(HD_CURRENT_TRANSFORM, xform);

        double fx = 0.0, fy = 0.0, fz = 0.0;

        if (manual_en)
        {
            fx = g_cmd_force_x.load(std::memory_order_relaxed);
            fy = g_cmd_force_y.load(std::memory_order_relaxed);
            fz = g_cmd_force_z.load(std::memory_order_relaxed);
        }

        if (attract_en)
        {
            double rx = pos[0] - g_origin_x.load(std::memory_order_relaxed);
            double ry = pos[1] - g_origin_y.load(std::memory_order_relaxed);
            double rz = pos[2] - g_origin_z.load(std::memory_order_relaxed);

            double tx = g_attract_target_x.load(std::memory_order_relaxed);
            double ty = g_attract_target_y.load(std::memory_order_relaxed);
            double tz = g_attract_target_z.load(std::memory_order_relaxed);

            double dx = tx - rx;
            double dy = ty - ry;
            double dz = tz - rz;

            double k = g_attract_k.load(std::memory_order_relaxed);
            double c = g_attract_c.load(std::memory_order_relaxed);

            fx += k * dx - c * vel[0];
            fy += k * dy - c * vel[1];
            fz += k * dz - c * vel[2];
        }

        /* External F/T relay (haptic frame, newtons). Independent from the
           spring gate so contact-force feedback can flow even when the
           distance-based attractor is disabled. */
        if (relay_en)
        {
            fx += g_relay_fx.load(std::memory_order_relaxed);
            fy += g_relay_fy.load(std::memory_order_relaxed);
            fz += g_relay_fz.load(std::memory_order_relaxed);
        }

        double mag = std::sqrt(fx * fx + fy * fy + fz * fz);
        if (mag > HapticDevice::kMaxForceN)
        {
            double s = HapticDevice::kMaxForceN / mag;
            fx *= s; fy *= s; fz *= s;
        }

        HDdouble force[3] = {fx, fy, fz};
        hdSetDoublev(HD_CURRENT_FORCE, force);
        g_servo_sample.error = hdGetError();
        hdEndFrame(hHD);

        g_servo_sample.position[0] = pos[0];
        g_servo_sample.position[1] = pos[1];
        g_servo_sample.position[2] = pos[2];
        g_servo_sample.velocity[0] = vel[0];
        g_servo_sample.velocity[1] = vel[1];
        g_servo_sample.velocity[2] = vel[2];
        g_servo_sample.force[0] = force[0];
        g_servo_sample.force[1] = force[1];
        g_servo_sample.force[2] = force[2];
        g_servo_sample.yaw = gimbal[0];
        g_servo_sample.pitch = gimbal[1];
        g_servo_sample.roll = gimbal[2];
        std::memcpy(g_servo_sample.transform, xform, sizeof(xform));
        g_servo_sample.timestamp = monotonic_seconds();
        g_servo_sample.valid = !HD_DEVICE_ERROR(g_servo_sample.error);

        return HD_CALLBACK_CONTINUE;
    }

    HDCallbackCode HDCALLBACK copy_cb(void *userData)
    {
        std::memcpy(userData, &g_servo_sample, sizeof(ServoSample));
        return HD_CALLBACK_DONE;
    }
}

HapticDevice::~HapticDevice()
{
    close();
}

bool HapticDevice::open(const char *deviceName)
{
    HDErrorInfo error;

#if defined(_WIN32)
    QueryPerformanceFrequency(&g_perf_freq);
    QueryPerformanceCounter(&g_perf_start);
#endif

    g_cmd_force_x.store(0.0);
    g_cmd_force_y.store(0.0);
    g_cmd_force_z.store(0.0);
    g_force_enabled.store(false);

    mDevice = hdInitDevice(const_cast<HDstring>(deviceName));
    if (HD_DEVICE_ERROR(error = hdGetError()))
    {
        hduPrintError(stderr, &error, "Failed to initialize the device");
        return false;
    }

    hdEnable(HD_FORCE_OUTPUT);
    if (HD_DEVICE_ERROR(error = hdGetError()))
    {
        hduPrintError(stderr, &error, "Failed to enable force output");
        hdDisableDevice(mDevice);
        mDevice = HD_INVALID_HANDLE;
        return false;
    }

    mServoHandle = hdScheduleAsynchronous(servo_cb, nullptr, HD_MAX_SCHEDULER_PRIORITY);
    hdStartScheduler();
    if (HD_DEVICE_ERROR(error = hdGetError()))
    {
        hduPrintError(stderr, &error, "Failed to start the scheduler");
        hdDisableDevice(mDevice);
        mDevice = HD_INVALID_HANDLE;
        return false;
    }
    mSchedulerStarted = true;
    return true;
}

void HapticDevice::close() noexcept
{
    g_force_enabled.store(false);
    g_attract_enabled.store(false);
    g_relay_enabled.store(false);
    g_origin_set.store(false);
    g_cmd_force_x.store(0.0);
    g_cmd_force_y.store(0.0);
    g_cmd_force_z.store(0.0);
    g_relay_fx.store(0.0);
    g_relay_fy.store(0.0);
    g_relay_fz.store(0.0);

    if (mSchedulerStarted)
    {
        hdStopScheduler();
        mSchedulerStarted = false;
    }
    if (mServoHandle != HD_INVALID_HANDLE)
    {
        hdUnschedule(mServoHandle);
        mServoHandle = HD_INVALID_HANDLE;
    }
    if (mDevice != HD_INVALID_HANDLE)
    {
        hdDisableDevice(mDevice);
        mDevice = HD_INVALID_HANDLE;
    }
}

bool HapticDevice::readLatest(HapticSample &out)
{
    if (mDevice == HD_INVALID_HANDLE)
    {
        out.valid = false;
        return false;
    }

    ServoSample snapshot{};
    hdScheduleSynchronous(copy_cb, &snapshot, HD_MIN_SCHEDULER_PRIORITY);

    out.x = snapshot.position[0];
    out.y = snapshot.position[1];
    out.z = snapshot.position[2];
    out.vx = snapshot.velocity[0];
    out.vy = snapshot.velocity[1];
    out.vz = snapshot.velocity[2];
    out.fx_applied = snapshot.force[0];
    out.fy_applied = snapshot.force[1];
    out.fz_applied = snapshot.force[2];
    out.yaw = snapshot.yaw;
    out.pitch = snapshot.pitch;
    out.roll = snapshot.roll;
    std::memcpy(out.transform, snapshot.transform, sizeof(snapshot.transform));
    out.timestamp = snapshot.timestamp;
    out.valid = snapshot.valid;
    return snapshot.valid;
}

void HapticDevice::setCommandedForce(double fx, double fy, double fz) noexcept
{
    g_cmd_force_x.store(fx, std::memory_order_relaxed);
    g_cmd_force_y.store(fy, std::memory_order_relaxed);
    g_cmd_force_z.store(fz, std::memory_order_relaxed);
}

void HapticDevice::setForceOutputEnabled(bool enabled) noexcept
{
    g_force_enabled.store(enabled, std::memory_order_relaxed);
}

bool HapticDevice::forceOutputEnabled() const noexcept
{
    return g_force_enabled.load(std::memory_order_relaxed);
}

void HapticDevice::setOrigin(double xAbs, double yAbs, double zAbs) noexcept
{
    g_origin_x.store(xAbs, std::memory_order_relaxed);
    g_origin_y.store(yAbs, std::memory_order_relaxed);
    g_origin_z.store(zAbs, std::memory_order_relaxed);
    g_origin_set.store(true, std::memory_order_relaxed);
}

void HapticDevice::setAttractEnabled(bool enabled) noexcept
{
    g_attract_enabled.store(enabled, std::memory_order_relaxed);
}

void HapticDevice::setAttractTarget(double xRelMm, double yRelMm, double zRelMm) noexcept
{
    g_attract_target_x.store(xRelMm, std::memory_order_relaxed);
    g_attract_target_y.store(yRelMm, std::memory_order_relaxed);
    g_attract_target_z.store(zRelMm, std::memory_order_relaxed);
}

void HapticDevice::setAttractGains(double stiffnessNperMm, double dampingNsPerMm) noexcept
{
    g_attract_k.store(stiffnessNperMm, std::memory_order_relaxed);
    g_attract_c.store(dampingNsPerMm, std::memory_order_relaxed);
}

void HapticDevice::setRelayForce(double fxN, double fyN, double fzN) noexcept
{
    g_relay_fx.store(fxN, std::memory_order_relaxed);
    g_relay_fy.store(fyN, std::memory_order_relaxed);
    g_relay_fz.store(fzN, std::memory_order_relaxed);
}

void HapticDevice::setRelayEnabled(bool enabled) noexcept
{
    g_relay_enabled.store(enabled, std::memory_order_relaxed);
}
