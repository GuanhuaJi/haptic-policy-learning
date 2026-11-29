#if defined(_WIN32)
#include <windows.h>
#include <conio.h>
#endif

#include <stdio.h>

#include <HD/hd.h>
#include <HDU/hduError.h>

#include "args.h"
#include "dashboard.h"
#include "telemetry.h"

static const char *safe_string(HDstring value)
{
    return value ? value : "<unavailable>";
}

int main(int argc, char **argv)
{
    HDErrorInfo error;
    HDSchedulerHandle servoHandle = HD_INVALID_HANDLE;
    HHD hHD = HD_INVALID_HANDLE;
    const char *deviceName = resolve_device_name(argc, argv);
    long frameLimit = resolve_frame_count(argc, argv);
    long framesEmitted = 0;
    int dashboardMode = (frameLimit == 0);

    enable_vt_processing();

    printf("OpenHaptics SDK Version: %s\n", safe_string(hdGetString(HD_VERSION)));
    printf("Initializing device: %s\n", deviceName ? deviceName : "<HD_DEFAULT_DEVICE>");
    fflush(stdout);

    hHD = hdInitDevice((HDstring)deviceName);
    if (HD_DEVICE_ERROR(error = hdGetError()))
    {
        hduPrintError(stderr, &error, "Failed to initialize the device");
        return 1;
    }

    printf("Connected: %s %s (Serial %s)\n",
           safe_string(hdGetString(HD_DEVICE_VENDOR)),
           safe_string(hdGetString(HD_DEVICE_MODEL_TYPE)),
           safe_string(hdGetString(HD_DEVICE_SERIAL_NUMBER)));
    fflush(stdout);

    servoHandle = hdScheduleAsynchronous(update_servo_callback, 0, HD_MAX_SCHEDULER_PRIORITY);
    hdStartScheduler();
    if (HD_DEVICE_ERROR(error = hdGetError()))
    {
        hduPrintError(stderr, &error, "Failed to start the scheduler");
        hdDisableDevice(hHD);
        return 1;
    }

    if (dashboardMode)
    {
        printf("\n");
        fflush(stdout);
    }

    while (1)
    {
        TelemetrySample sample;
        hdScheduleSynchronous(copy_sample_callback, &sample, HD_MIN_SCHEDULER_PRIORITY);

        if (HD_DEVICE_ERROR(sample.error))
        {
            hduPrintError(stderr, &sample.error, "Device error");
            break;
        }

        framesEmitted++;

        if (dashboardMode)
        {
            print_dashboard(&sample, framesEmitted, framesEmitted == 1);
        }
        else
        {
            print_log_line(&sample);
        }

        if (frameLimit > 0 && framesEmitted >= frameLimit)
        {
            break;
        }

#if defined(_WIN32)
        if (dashboardMode && _kbhit())
        {
            int key = _getch();
            if (key == 'q' || key == 'Q' || key == 27)
            {
                break;
            }
        }
        Sleep(50);
#endif
    }

    if (dashboardMode)
    {
        printf("\n");
        fflush(stdout);
    }

    hdStopScheduler();
    if (servoHandle != HD_INVALID_HANDLE)
    {
        hdUnschedule(servoHandle);
    }
    if (hHD != HD_INVALID_HANDLE)
    {
        hdDisableDevice(hHD);
    }

    return 0;
}
