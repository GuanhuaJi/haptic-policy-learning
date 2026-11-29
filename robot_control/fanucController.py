from math import asin
from math import sin
from math import cos
from math import atan2
from math import sqrt
from math import pi

import numpy as np


class FANUCController:
    
    def __init__(self):

        # Kinematics Parameters.
        self.__Bz = 0.33
        self.__L1x = 0.05
        self.__L2z = 0.44
        self.__L3x = 0.42
        self.__L3z = 0.035
        self.__R3 = sqrt(self.__L3x ** 2 + self.__L3z ** 2)
        self.__phi = atan2(self.__L3z, self.__L3x)

        # Impedance Parameters (N/m) or (Nm/degree).
        # self.__Kx = -1200
        # self.__Ky = 1200
        # self.__Kz = 1200
        # These are NOT the gains the robot runs on -- those are the Kp/Kd
        # arrays built inside fanucXYZYawConverter and sent to the RTOS. Two
        # things still read these:
        #   * impedanceOffset(), the older path that admittance_controller.py
        #     uses (Kx/Ky/Kz/KYaw);
        #   * the contact-force guard in fanucXYZYawConverter, as Kp_pos, where
        #     the SIGN carries the axis-direction convention (Kx is negative to
        #     absorb a frame flip, so this is a signed conversion factor, not a
        #     physical stiffness) and the magnitude converts a force excess into
        #     a retreat distance.
        #
        # For that second use the magnitude ought to track the real translational
        # Kp sent to the RTOS, and it does not: 1200 here against 600 there, a
        # factor of two, so the guard would under-estimate its retreat distance
        # by half. Harmless as configured -- the guard is inert at a 100 N limit
        # and a 0 release step -- but fix it before ever enabling that guard.
        #
        # Dx/Dy/Dz used to feed Kd_pos in the impedance pre-compensation. That
        # was removed with the move to pure position following, so they are gone
        # rather than left sitting here looking like live tuning knobs.
        self.__Kx = -1200
        self.__Ky = 1200
        self.__Kz = 1200
        self.__KYaw = 0.5

        # working for marker
        # self.__Kx = -400
        # self.__Ky = 400
        # self.__Kz = 400
        # self.__Dx = -10
        # self.__Dy = 10
        # self.__Dz = 10
        # self.__KYaw = 0.5

        # self.__Kx = -600
        # self.__Ky = 600
        # self.__Kz = 600
        # self.__Dx = -45
        # self.__Dy = 45
        # self.__Dz = 45
        # self.__KYaw = 0.5


        # in use
        # self.__Kx = -600
        # self.__Ky = 600
        # self.__Kz = 600
        # self.__Dx = -20
        # self.__Dy = 20
        # self.__Dz = 20
        # self.__KYaw = 0.5

        # self.__Kx = -1200
        # self.__Ky = 1200
        # self.__Kz = 1200
        # self.__Dx = -70
        # self.__Dy = 70
        # self.__Dz = 70
        # self.__KYaw = 0.5


        # self.__Kx = -1500
        # self.__Ky = 1500
        # self.__Kz = 1500
        # self.__Dx = -150
        # self.__Dy = 150
        # self.__Dz = 150
        # self.__KYaw = 0.5

        # Contact-aware force guard. This is not a physical hard cap because
        # robot inertia and network delay can still create transient spikes,
        # but once a measured axis exceeds this force the command is biased
        # away from contact instead of continuing to follow the tele-op target.
        self.__contact_force_limit = 100.0
        self.__max_contact_release_step = 0.0


        # self.__Kx = -800
        # self.__Ky = 800
        # self.__Kz = 800
        # self.__Dx = -40
        # self.__Dy = 40
        # self.__Dz = 40
        # self.__KYaw = 0.5
        # self.__lock_epsilon = 0.02

        # self.__Kx = -400
        # self.__Ky = 400
        # self.__Kz = 400
        # self.__Dx = -40
        # self.__Dy = 40
        # self.__Dz = 40
        # self.__KYaw = 0.5


        # self.__Kx = -200
        # self.__Ky = 200
        # self.__Kz = 200
        # self.__Dx = -40
        # self.__Dy = 40
        # self.__Dz = 40
        # self.__KYaw = 0.5

        # The back-drive lock and the impedance pre-compensation it went with
        # were removed in favour of pure position following; see
        # fanucXYZYawConverter. The flag is retained, permanently False, only so
        # resetBackDriveLock() / isBackDriveLocked() keep working for the four
        # external call sites that use them.
        self.__BackDriveLock = np.array([False, False, False])

    """
    J1P, J2P, J3P representing FANUC J1, J2, J3 position in degrees.

    Return: 3-element tuple, the world frame position of the intersection point of J4, J5, and J6.
    Position is in meters.
    """
    def fanucFK(self, J1P, J2P, J3P):
        J1Pr = J1P * pi / 180
        J2Pr = J2P * pi / 180
        J3Pr = -J3P * pi / 180
        Gz = self.__Bz + self.__L2z * cos(J2Pr) + self.__R3 * sin((self.__phi - J2Pr - J3Pr))
        GxGySq = self.__L1x + self.__L2z * sin(J2Pr) + self.__R3 * cos(self.__phi - J2Pr - J3Pr)
        Gx = cos(J1Pr) * GxGySq
        Gy = sin(J1Pr) * GxGySq
        return [Gx, Gy, Gz]


    """
    Gx, Gy, Gz represent the position of the FANUC robot end-effector position in meters.
    (Home position is 0.47, 0, 0.805)
    Yaw is the gripper z-axis direction in degrees.
    We always assume the end-effector is pointing downward.

    Return: 6-element tuple, Joint position in degrees. J4 and J6 will always be zero.
    """
    def fanucIK(self, Gx, Gy, Gz, Yaw):
        J1Pr = atan2(Gy, Gx)

        A = Gz - self.__Bz
        B = sqrt(Gx ** 2 + Gy ** 2) - self.__L1x

        RHS1 = (A ** 2 + B ** 2 + self.__L2z ** 2 - self.__R3 ** 2) / (2 * self.__L2z)
        RHS2 = (A ** 2 + B ** 2 + self.__R3 ** 2 - self.__L2z ** 2) / (2 * self.__R3)

        phi2 = atan2(A, B)
        J2Pr = asin(RHS1 / sqrt(A ** 2 + B ** 2)) - phi2
        phi3 = atan2(B, A)
        J3Pr = self.__phi + phi3 - asin(RHS2 / sqrt(A ** 2 + B ** 2)) - J2Pr

        J1P = J1Pr * 180 / pi
        J2P = J2Pr * 180 / pi
        J3P = -J3Pr * 180 / pi
        J5P = -90 + J2P - J3P
        J6P = -J1P + Yaw
        return [J1P, J2P, J3P, 0, J5P, J6P]
    
    """
    A very simple example implemtation of admittance control.
    Gx: nominal target X position.
    Gy: nominal target Y position.
    Gz: nominal target Z position.
    Yaw: nominal target Yaw in degrees.
    Fx: X direction force.
    Fy: Y direction force.
    Fz: Z direction force.
    Tz: Z direction torque.

    return 4 element list, target Cartesian position in X, Y, Z, Yaw
    """
    def impedanceOffset(self, Gx, Gy, Gz, Yaw, Fx, Fy, Fz, Tz):
        Gx_new = Gx + Fx / self.__Kx
        Gy_new = Gy - Fy / self.__Ky
        Gz_new = Gz - Fz / self.__Kz
        Yaw_new = Yaw - Tz / self.__KYaw
        return [Gx_new, Gy_new, Gz_new, Yaw_new]
    
    """
    Convert the four positions to 30 UDP control signals.

    Position is forwarded unmodified: P^F_{t,2} = P^F. The commanded pose goes
    to the RTOS exactly as the teleop side asked for it, and the only compliance
    left in the system is the RTOS impedance loop itself plus the operator's own
    hand on the haptic stylus.

    Two mechanisms used to sit here and were removed deliberately:

      * The impedance pre-compensation P^F_{t,1} = P^F - (F - Kd*V) / Kp, which
        offset the target to cancel the sag the RTOS impedance loop develops
        under load. With Kp = 600 N/m that sag is about 17 mm at 10 N, so
        dropping the pre-compensation means contact now visibly pushes the robot
        off its commanded pose. That is intended: the deflection is a
        predictable, monotonic error the operator corrects by pushing a little
        further, which is easier to reason about than a target that moves on its
        own.

      * The back-drive lock, which froze an axis at the measured position S^F
        whenever the force reversed the intended direction of travel. It fought
        the pre-compensation directly -- it froze at Q^F, the already-sagged
        measured pose, discarding whatever the compensation had just added -- and
        with lock_epsilon effectively disabling the magnitude test it engaged on
        any reversal at all, locking the operator out of that axis until the
        commanded pose moved F/Kp past the robot.

    Net effect: one compliance path (through the operator) instead of three
    interacting ones. The contact-force guard below is kept, since it is a
    safety limit rather than a compliance mechanism.

    Gx, Gy, Gz: nominal target position P^F (m). Forwarded unchanged.
    GYaw:      nominal target yaw (rad). Forwarded unchanged.
    Qx, Qy, Qz: current measured EE position Q^F (m), from the RTOS state
               packet. Used only by the contact-force guard.
    Fx, Fy, Fz: external force readings F (N). Used only by the guard.
    Vx, Vy, Vz: current measured EE linear velocity (m/s), from the RTOS
               state packet (13th, 14th, 15th doubles). Unused now that the
               pre-compensation is gone; kept in the signature because four
               call sites pass it.

    Home position is (0.49, 0, 0.14, 0).
    """
    def fanucXYZYawConverter(self, Gx, Gy, Gz, GYaw, Qx, Qy, Qz, Fx, Fy, Fz, Vx, Vy, Vz,
                             fixed_euler=None):
        
        # Virtual M/K/D the RTOS renders around the commanded pose. The FANUC has
        # no joint-torque interface, so the RTOS cannot do true impedance
        # control: it reads the F/T sensor and servos to where a virtual
        # mass-spring-damper would sit. Force in, position out -- these are
        # impedance *parameters* realised by an admittance loop.
        Mass = np.array([2, 2, 2])
        Inertia = np.array([2, 2, 0.2])
        # Swept translation and rotation on the robot and kept what felt best,
        # which turned out to be the values already in place -- so these are
        # unchanged from before the sweep. The findings are recorded here so the
        # sweep does not have to be repeated:
        #
        #   zeta = Kd / (2*sqrt(Kp*inertia))   overshoot; keep above 1
        #   tau  = Kd / Kp                     response time constant
        #   sag  = F / Kp                      how far contact force pushes the
        #                                      robot off its commanded pose
        #
        #   translation  600/300 -> zeta 4.33, tau 0.50 s, sag 16.7 mm at 10 N
        #   rotation     200/250 -> zeta 6.25, tau 1.25 s
        #
        # Three things that bit during tuning and are worth not rediscovering:
        #
        #  * Kp and Kd are not independent knobs. With Kp fixed,
        #    tau = 2*zeta*sqrt(inertia/Kp), so speeding up the response spends
        #    damping margin one for one -- there is no fast-and-heavily-damped
        #    setting. Rotation's zeta = 1 floor sits at tau = 0.20 s.
        #  * Dropping Kd alone is the dangerous direction. 1200/12 -- the old
        #    pre-compensation model gains -- lands at zeta = 0.12, roughly 68%
        #    overshoot. This loop is active rather than passive, so there is no
        #    inherent dissipation to fall back on.
        #  * The rotational 10:1 rx/ry-to-rz ratio is load-bearing: with
        #    inertias of 2 and 0.2 it is exactly what puts all three axes on the
        #    same zeta. Scale rz with the others or the axes diverge.
        #
        # tau = 1.25 s on rotation is slow -- about 37 deg of lag at a 30 deg/s
        # wrist rate, five times translation's 0.50 s -- and it also caps how
        # aggressive --float-yaw can usefully get, since that loop closes through
        # this lag. It was tried faster (Kd_rot 80 gives zeta 2.0 at tau 0.40 s)
        # and the original still felt better, so the lag is accepted knowingly.

        Kp = np.array([600, 600, 600, 200, 200, 20])
        Kd = np.array([300, 300, 300, 250, 250, 25])

        P_t = np.array([Gx, Gy, Gz], dtype=float)
        Q_t = np.array([Qx, Qy, Qz], dtype=float)
        F_t = np.array([Fx, Fy, Fz], dtype=float)
        # Still needed by the contact-force guard: its sign encodes the axis
        # direction convention (Kx is negative to absorb a frame flip, which is
        # why this is a signed conversion factor and not a physical stiffness),
        # and its magnitude converts a force excess into a retreat distance.
        Kp_pos = np.array([self.__Kx, self.__Ky, self.__Kz], dtype=float)

        # Pure position following. See the docstring for what used to be here
        # and why it went.
        P_t2 = P_t.copy()

        for i in range(3):
            force_abs = abs(F_t[i])
            if force_abs <= self.__contact_force_limit or Kp_pos[i] == 0:
                continue

            release_dir = np.sign(-F_t[i] / Kp_pos[i])
            if release_dir == 0:
                continue

            force_excess = force_abs - self.__contact_force_limit
            release_step = min(
                force_excess / abs(Kp_pos[i]),
                self.__max_contact_release_step,
            )
            guarded_target = Q_t[i] + release_dir * release_step

            # If the current command is still pushing into contact, or is not
            # backing out enough, replace it with the guarded release target.
            commanded_release = (P_t2[i] - Q_t[i]) * release_dir
            if commanded_release < release_step:
                P_t2[i] = guarded_target

        TCP_d_pos = P_t2
        # Orientation command [3:6] sent to the RTOS. The RTOS interprets it
        # as R = Rx(-e2) Ry(-e1) Rz(-e0) (pinned empirically in commit
        # 76c829c, residual < 0.11 deg); baseline [0, 0, pi] = gripper down.
        # Default: e0 tracks the teleop yaw, e1=0, e2=pi (straight down). When
        # fixed_euler (a 3-tuple in radians) is supplied, the gripper holds
        # that constant orientation and the teleop yaw is ignored.
        if fixed_euler is None:
            TCP_d_euler = np.array([GYaw, 0, np.pi])
        else:
            TCP_d_euler = np.array(fixed_euler, dtype=float)
        TCP_d_vel = np.zeros(6)

        # Ordering here is
        #   [0:3] pos, [3:6] euler, [6:12] vel, [12:18] Kp, [18:24] Kd,
        #   [24:27] Mass, [27:30] Inertia
        # which contradicts docs/robot-control-procedure.md in the
        # Haptic-Robot-Learning repo, where the RTOS is documented as expecting
        #   [12:15] Mass, [15:18] Inertia, [18:24] Kp, [24:30] Kd
        # -- everything from index 12 transposed. The doc also lists Kp/Kd
        # ending in 200/250 against the 20/25 sent here, and Inertia [2,2,2]
        # against [2,2,0.2].
        #
        # The doc is the stale one. Under its layout the RTOS would have been
        # receiving M = 600 kg, K = 300 N/m, D = 2 N*s/m, i.e. zeta = 0.002 at
        # 0.11 Hz -- a 9-second, essentially undamped wallow that nobody could
        # have run without noticing. This layout instead puts all three
        # rotational axes at exactly zeta = 6.25 (200/250/2, 200/250/2,
        # 20/25/0.2), which is the signature of a deliberately tuned set.
        #
        # Still worth confirming empirically, since it also pins the units:
        # hold a fixed command, push the EE with a known force, check
        # (curr - cmd) ~ F / K.
        UDP_cmd = np.hstack([TCP_d_pos, TCP_d_euler, TCP_d_vel, Kp, Kd, Mass, Inertia])
        return UDP_cmd.tolist()

    """
    No-op retained for compatibility. The back-drive lock was removed when
    fanucXYZYawConverter moved to pure position following, so there is nothing
    left to clear -- but four call sites invoke this on a pedal edge or a
    recovery transition, and they are correct to want a lock reset if one ever
    comes back. Kept rather than deleted so those call sites stay meaningful.
    """
    def resetBackDriveLock(self):
        self.__BackDriveLock = np.array([False, False, False])

    """
    Always False now: pure position following never locks. Retained for
    callers that report or branch on the lock state.
    """
    def isBackDriveLocked(self):
        return self.__BackDriveLock


if __name__ == "__main__":
    fc = FANUCController()
    position = fc.fanucFK(0, 0, 0)
    position.append(0)
    print(f"Home position estimated: {position[0]:.3f}, {position[1]:.3f}, {position[2]:.3f}.")
    angles = fc.fanucIK(*position)
    print(f"Home angle estimated: {angles[0]:.3f}, {angles[1]:.3f}, {angles[2]:.3f}, {angles[3]:.3f}, {angles[4]:.3f}, {angles[5]:.3f}.")
