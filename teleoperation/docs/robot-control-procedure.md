# Robot control procedure

Simulink / RTOS-side procedure for the dual-arm FANUC LR Mate 200 setup: launching the experiment, manual jogging, impedance-control inputs, and recovery from common faults.

> Recorded: Sunday, April 26, 2026 — 2:06 PM
> See also: [Windows ↔ Ubuntu procedure](./windows-ubuntu-procedure.md) for the haptic sender / receiver side.

## 1. Main robot experiment (Simulink → RTOS)

1. Open the project `Dual-Arm-simultanuous-control` and hit **Run** — this compiles the Simulink project and copies it to the target.
2. If a compile / link error appears:

   * Reboot the RTOS.

   * Confirm the LAN cable is firmly connected.
3. After reboot, click **Applications**, then hit the green **Start** button to compile.
4. Open **Control Panel → File → Instrument Panel**:

   * Open the **experiment** folder, select the `.slrtip` file, and open it — the control panel opens.

   * Select the program under `TargetPC/…`.

   * Hit the green **Start** button on the **Application** tab.

   * Hit the **Start** button on the top left.

   * Push **Brake off**.

   * You can now control the robot with position commands.

## 2. Manual robot control (JOG)

* **JOG Joint** — control the machine manually.

  * **OVR**: speed override.

  * **J No.**: joint number to move.

  * Click **(Start)** → click **(Stop)** to jog.

## 3. Impedance control — robot input vector (30 dims)

The robot receives a 30-dimensional vector:

| Slice     | Size | Meaning            | Default                          |
| --------- | ---- | ------------------ | -------------------------------- |
| `[0:3]`   | 3    | Position `x, y, z` | —                                |
| `[3:6]`   | 3    | Euler angles       | —                                |
| `[6:12]`  | 6    | Target velocity    | `[0, 0, 0, 0, 0, 0]`             |
| `[12:15]` | 3    | Mass               | `[2, 2, 2]`                      |
| `[15:18]` | 3    | Inertia            | `[2, 2, 2]`                      |
| `[18:24]` | 6    | `Kp` (stiffness)   | `[600, 600, 600, 200, 200, 200]` |
| `[24:30]` | 6    | `Kd` (damping)     | `[300, 300, 300, 250, 250, 250]` |

## 4. Accident / emergency recovery

If something goes wrong:

1. **JOG Pos Run** → return to home position.
2. Reset the alarm.
3. Move the robot upward via **JOG No. 2** if it is stuck against a surface.

## 5. Accidentally closed the application window

Reopen the Simulink Real-Time Explorer from the MATLAB command line:

```matlab
slrtexpr
```

## 6. Change boundary limitation

Edit `init_LRMate200_Dual.m`:

1. Double-click `init_LRMate200_Dual.m` to open it.
2. Search for `boundary_min`.
3. Update the per-axis limits — for example:

   ```matlab
   ri(2).boundary_min = [-1, -1, -0.35];   % x, y, z
   ```
