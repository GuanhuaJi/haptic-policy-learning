#pragma once

#include <HD/hd.h>

struct HapticSample
{
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    double vx = 0.0;
    double vy = 0.0;
    double vz = 0.0;
    double fx_applied = 0.0;
    double fy_applied = 0.0;
    double fz_applied = 0.0;
    /* HD_CURRENT_GIMBAL_ANGLES, radians. Convention used here:
       yaw = gimbal[0], pitch = gimbal[1], roll = gimbal[2]. */
    double yaw = 0.0;
    double pitch = 0.0;
    double roll = 0.0;
    /* HD_CURRENT_TRANSFORM: column-major 4x4 end-effector pose. Layout is
       transform[col*4 + row], so the 3x3 rotation lives at indices
       0,1,2, 4,5,6, 8,9,10 and the translation at 12,13,14. */
    double transform[16] = {
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    };
    double timestamp = 0.0;
    bool valid = false;
};

class HapticDevice
{
public:
    /* Touch peak force per the 3D Systems datasheet is 3.3 N; we cap at 2.0 N
       as a safety margin so a commanded vector never asks for the device's
       absolute peak. */
    static constexpr double kMaxForceN = 3.0;

    HapticDevice() = default;
    ~HapticDevice();

    HapticDevice(const HapticDevice &) = delete;
    HapticDevice &operator=(const HapticDevice &) = delete;

    bool open(const char *deviceName);
    void close() noexcept;

    /* Pulls the latest snapshot from the servo loop via hdScheduleSynchronous.
       Returns true when the snapshot is valid. */
    bool readLatest(HapticSample &out);

    /* Updates the commanded force (newtons) read by the servo loop on the next
       tick. The vector is magnitude-clipped to kMaxForceN before being written
       to HD_CURRENT_FORCE. Output is gated by setForceOutputEnabled(true). */
    void setCommandedForce(double fx, double fy, double fz) noexcept;
    void setForceOutputEnabled(bool enabled) noexcept;
    bool forceOutputEnabled() const noexcept;

    /* Origin in absolute device coordinates (mm). All attractor target
       coordinates are interpreted relative to this origin so the field tracks
       the user's reference frame across re-zeroing. */
    void setOrigin(double xAbs, double yAbs, double zAbs) noexcept;

    /* 3D spring attractor. When enabled, the servo loop adds
         F = k * (target - rel_pos) - c * vel
       to the commanded force, where rel_pos = pos - origin. The net is then
       magnitude-clipped to kMaxForceN. The further the stylus is from target,
       the harder it pulls back; at the target the force is purely damping. */
    void setAttractEnabled(bool enabled) noexcept;
    void setAttractTarget(double xRelMm, double yRelMm, double zRelMm) noexcept;
    void setAttractGains(double stiffnessNperMm, double dampingNsPerMm) noexcept;

    /* External force relay (newtons in haptic frame). The servo loop adds
       this directly to the output force before the global magnitude clip.
       Gated independently from the attractor via setRelayEnabled(), so the
       operator can disable the distance-based spring while keeping contact-
       force feedback flowing (or vice versa). Caller is responsible for axis
       remap and scaling -- this method takes pre-converted haptic-frame
       newtons. */
    void setRelayForce(double fxN, double fyN, double fzN) noexcept;
    void setRelayEnabled(bool enabled) noexcept;

private:
    HHD mDevice = HD_INVALID_HANDLE;
    HDSchedulerHandle mServoHandle = HD_INVALID_HANDLE;
    bool mSchedulerStarted = false;
};
