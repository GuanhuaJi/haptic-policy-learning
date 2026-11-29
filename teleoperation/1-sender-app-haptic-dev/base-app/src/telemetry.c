#include "telemetry.h"

#include <string.h>

#include <HD/hd.h>

static TelemetrySample gServoSample;

HDCallbackCode HDCALLBACK update_servo_callback(void *userData)
{
    HHD hHD = hdGetCurrentDevice();

    hdBeginFrame(hHD);
    hdGetDoublev(HD_CURRENT_POSITION, gServoSample.position);
    hdGetDoublev(HD_CURRENT_VELOCITY, gServoSample.velocity);
    hdGetDoublev(HD_CURRENT_GIMBAL_ANGLES, gServoSample.gimbalAngles);
    hdGetDoublev(HD_CURRENT_JOINT_ANGLES, gServoSample.jointAngles);
    hdGetIntegerv(HD_CURRENT_BUTTONS, &gServoSample.buttons);
    gServoSample.error = hdGetError();
    hdEndFrame(hHD);

    return HD_CALLBACK_CONTINUE;
}

HDCallbackCode HDCALLBACK copy_sample_callback(void *userData)
{
    memcpy(userData, &gServoSample, sizeof(TelemetrySample));
    return HD_CALLBACK_DONE;
}
