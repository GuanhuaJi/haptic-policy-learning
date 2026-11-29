#if defined(_WIN32)
#include <windows.h>
#endif

#include <string.h>
#include <stdio.h>

#include <HD/hd.h>

static const char *safe_string(HDstring value)
{
    return value ? value : "<unavailable>";
}

static const char *resolve_device_name(int argc, char **argv)
{
    if (argc > 2 && argv[2] != NULL && argv[2][0] != '\0')
    {
        return argv[2];
    }

    return NULL;
}

int main(int argc, char **argv)
{
    HDstring sdkVersion = hdGetString(HD_VERSION);
    HDErrorInfo error;
    const char *deviceName = resolve_device_name(argc, argv);

    printf("OpenHaptics SDK Version: %s\n", safe_string(sdkVersion));
    fflush(stdout);

    if (argc > 1 && strcmp(argv[1], "--version-only") == 0)
    {
        return 0;
    }

    printf("Initializing device: %s\n", deviceName ? deviceName : "<HD_DEFAULT_DEVICE>");
    fflush(stdout);

    HHD device = hdInitDevice((HDstring)deviceName);

    if (HD_DEVICE_ERROR(error = hdGetError()))
    {
        fprintf(stderr, "Failed to initialize device: %s\n", hdGetErrorString(error.errorCode));
        return 1;
    }

    {
        HDstring driverVersion = hdGetString(HD_DEVICE_DRIVER_VERSION);
        HDstring vendor = hdGetString(HD_DEVICE_VENDOR);
        HDstring model = hdGetString(HD_DEVICE_MODEL_TYPE);
        HDstring serialNumber = hdGetString(HD_DEVICE_SERIAL_NUMBER);
        HDdouble workspace[6] = {0};
        HDdouble nominalMaxForce = 0.0;
        HDdouble nominalMaxStiffness = 0.0;

        hdGetDoublev(HD_USABLE_WORKSPACE_DIMENSIONS, workspace);
        hdGetDoublev(HD_NOMINAL_MAX_FORCE, &nominalMaxForce);
        hdGetDoublev(HD_NOMINAL_MAX_STIFFNESS, &nominalMaxStiffness);

        if (HD_DEVICE_ERROR(error = hdGetError()))
        {
            fprintf(stderr, "Failed to query device capabilities: %s\n", hdGetErrorString(error.errorCode));
            hdDisableDevice(device);
            return 1;
        }

        printf("Driver Version: %s\n", safe_string(driverVersion));
        printf("Vendor: %s\n", safe_string(vendor));
        printf("Model: %s\n", safe_string(model));
        printf("Serial Number: %s\n", safe_string(serialNumber));
        printf(
            "Usable Workspace (mm): [%g, %g, %g, %g, %g, %g]\n",
            workspace[0],
            workspace[1],
            workspace[2],
            workspace[3],
            workspace[4],
            workspace[5]);
        printf("Nominal Max Force (N): %g\n", nominalMaxForce);
        printf("Nominal Max Stiffness: %g\n", nominalMaxStiffness);
    }

    hdDisableDevice(device);
    return 0;
}