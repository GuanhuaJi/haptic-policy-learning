#include "dashboard.h"

#include <stdio.h>

#if defined(_WIN32)
#include <windows.h>
#endif

#include <HD/hd.h>

void enable_vt_processing(void)
{
#if defined(_WIN32)
    HANDLE hOut = GetStdHandle(STD_OUTPUT_HANDLE);
    DWORD mode = 0;
    if (hOut == INVALID_HANDLE_VALUE) return;
    if (!GetConsoleMode(hOut, &mode)) return;
    SetConsoleMode(hOut, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
#endif
}

void print_dashboard(const TelemetrySample *s, long frameNumber, int firstFrame)
{
    if (!firstFrame)
    {
        printf("\x1b[%dA", DASHBOARD_LINES);
    }

    printf("\x1b[2K== Haptic Telemetry ==                                                  \n");
    printf("\x1b[2KFrame : %-10ld    (Press q to quit)\n", frameNumber);
    printf("\x1b[2K\n");
    printf("\x1b[2KPosition (mm)    x=%+8.2f   y=%+8.2f   z=%+8.2f\n",
           s->position[0], s->position[1], s->position[2]);
    printf("\x1b[2KVelocity (mm/s)  x=%+8.1f   y=%+8.1f   z=%+8.1f\n",
           s->velocity[0], s->velocity[1], s->velocity[2]);
    printf("\x1b[2KGimbal   (rad)   r=%+8.3f   p=%+8.3f   y=%+8.3f\n",
           s->gimbalAngles[0], s->gimbalAngles[1], s->gimbalAngles[2]);
    printf("\x1b[2KJoint    (rad)   q1=%+7.3f   q2=%+7.3f   q3=%+7.3f\n",
           s->jointAngles[0], s->jointAngles[1], s->jointAngles[2]);
    printf("\x1b[2KButtons          0x%X   B1:%s  B2:%s\n",
           (unsigned)s->buttons,
           (s->buttons & HD_DEVICE_BUTTON_1) ? "ON " : "off",
           (s->buttons & HD_DEVICE_BUTTON_2) ? "ON " : "off");

    fflush(stdout);
}

void print_log_line(const TelemetrySample *s)
{
    printf(
        "Pos[% 7.2f % 7.2f % 7.2f] mm  "
        "Vel[% 6.1f % 6.1f % 6.1f]  "
        "Gimbal[% 5.2f % 5.2f % 5.2f] rad  "
        "Joint[% 5.2f % 5.2f % 5.2f] rad  "
        "Btn=0x%X\n",
        s->position[0], s->position[1], s->position[2],
        s->velocity[0], s->velocity[1], s->velocity[2],
        s->gimbalAngles[0], s->gimbalAngles[1], s->gimbalAngles[2],
        s->jointAngles[0], s->jointAngles[1], s->jointAngles[2],
        (unsigned)s->buttons);
    fflush(stdout);
}
