#ifndef BASE_APP_TELEMETRY_H
#define BASE_APP_TELEMETRY_H

#include <HD/hd.h>
#include <HDU/hduVector.h>

typedef struct
{
    hduVector3Dd position;
    hduVector3Dd velocity;
    hduVector3Dd gimbalAngles;
    hduVector3Dd jointAngles;
    HDint buttons;
    HDErrorInfo error;
} TelemetrySample;

HDCallbackCode HDCALLBACK update_servo_callback(void *userData);
HDCallbackCode HDCALLBACK copy_sample_callback(void *userData);

#endif /* BASE_APP_TELEMETRY_H */
