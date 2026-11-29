#if defined(_WIN32)
#include <windows.h>
#include <conio.h>
#endif

#include <math.h>
#include <stdio.h>
#include <string.h>

#include <HD/hd.h>
#include <HDU/hduError.h>
#include <HDU/hduVector.h>

typedef struct
{
    hduVector3Dd position;
    HDErrorInfo error;
} DeviceData;

typedef enum
{
    DIRECTION_NEUTRAL = 0,
    DIRECTION_UP,
    DIRECTION_DOWN,
    DIRECTION_LEFT,
    DIRECTION_RIGHT
} Direction;

static DeviceData gServoDeviceData;

static const double kDirectionThresholdMm = 10.0;

static const char *resolve_device_name(int argc, char **argv)
{
    if (argc > 1 && argv[1] != NULL && argv[1][0] != '\0')
    {
        return argv[1];
    }

    return NULL;
}

static const char *direction_name(Direction direction)
{
    switch (direction)
    {
    case DIRECTION_UP:
        return "up";
    case DIRECTION_DOWN:
        return "down";
    case DIRECTION_LEFT:
        return "left";
    case DIRECTION_RIGHT:
        return "right";
    default:
        return "neutral";
    }
}

static Direction classify_direction(const hduVector3Dd origin, const hduVector3Dd current)
{
    double deltaX = current[0] - origin[0];
    double deltaY = current[1] - origin[1];

    if (fabs(deltaX) < kDirectionThresholdMm && fabs(deltaY) < kDirectionThresholdMm)
    {
        return DIRECTION_NEUTRAL;
    }

    if (fabs(deltaX) >= fabs(deltaY))
    {
        return deltaX >= 0.0 ? DIRECTION_RIGHT : DIRECTION_LEFT;
    }

    return deltaY >= 0.0 ? DIRECTION_UP : DIRECTION_DOWN;
}

HDCallbackCode HDCALLBACK update_device_callback(void *userData)
{
    (void)userData;

    hdBeginFrame(hdGetCurrentDevice());
    hdGetDoublev(HD_CURRENT_POSITION, gServoDeviceData.position);
    gServoDeviceData.error = hdGetError();
    hdEndFrame(hdGetCurrentDevice());

    return HD_CALLBACK_CONTINUE;
}

HDCallbackCode HDCALLBACK copy_device_data_callback(void *userData)
{
    DeviceData *deviceData = (DeviceData *)userData;
    memcpy(deviceData, &gServoDeviceData, sizeof(DeviceData));
    return HD_CALLBACK_DONE;
}

int main(int argc, char **argv)
{
    HDErrorInfo error;
    HDSchedulerHandle updateHandle = HD_INVALID_HANDLE;
    DeviceData currentData;
    hduVector3Dd origin;
    Direction previousDirection = DIRECTION_NEUTRAL;
    HHD device = HD_INVALID_HANDLE;
    const char *deviceConfigName = resolve_device_name(argc, argv);

    printf("OpenHaptics SDK Version: %s\n", hdGetString(HD_VERSION));
    printf("Initializing device: %s...\n", deviceConfigName ? deviceConfigName : "<HD_DEFAULT_DEVICE>");
    fflush(stdout);

    device = hdInitDevice((HDstring)deviceConfigName);
    if (HD_DEVICE_ERROR(error = hdGetError()))
    {
        hduPrintError(stderr, &error, "Failed to initialize the device");
        return 1;
    }

    printf("Device initialized. Starting scheduler...\n");
    fflush(stdout);

    updateHandle = hdScheduleAsynchronous(update_device_callback, 0, HD_MAX_SCHEDULER_PRIORITY);
    hdStartScheduler();
    if (HD_DEVICE_ERROR(error = hdGetError()))
    {
        hduPrintError(stderr, &error, "Failed to start the scheduler");
        hdDisableDevice(device);
        return 1;
    }

    printf("Scheduler started. Capturing origin...\n");
    fflush(stdout);

    hdScheduleSynchronous(copy_device_data_callback, &currentData, HD_MIN_SCHEDULER_PRIORITY);
    memcpy(origin, currentData.position, sizeof(origin));

    printf("Direction monitor started.\n");
    printf("Origin locked at: (%g, %g, %g) mm\n", origin[0], origin[1], origin[2]);
    printf("Move the stylus. Press q to quit.\n");
    fflush(stdout);

    while (1)
    {
        double deltaX;
        double deltaY;
        Direction direction;

        hdScheduleSynchronous(copy_device_data_callback, &currentData, HD_MIN_SCHEDULER_PRIORITY);

        if (HD_DEVICE_ERROR(currentData.error))
        {
            hduPrintError(stderr, &currentData.error, "Device error detected");
            break;
        }

        deltaX = currentData.position[0] - origin[0];
        deltaY = currentData.position[1] - origin[1];
        direction = classify_direction(origin, currentData.position);

        if (direction != previousDirection)
        {
            printf(
                "Direction: %s | dx=%0.2f mm | dy=%0.2f mm | position=(%0.2f, %0.2f, %0.2f)\n",
                direction_name(direction),
                deltaX,
                deltaY,
                currentData.position[0],
                currentData.position[1],
                currentData.position[2]);
            fflush(stdout);
            previousDirection = direction;
        }

#if defined(_WIN32)
        if (_kbhit())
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

    hdStopScheduler();
    if (updateHandle != HD_INVALID_HANDLE)
    {
        hdUnschedule(updateHandle);
    }
    if (device != HD_INVALID_HANDLE)
    {
        hdDisableDevice(device);
    }

    return 0;
}