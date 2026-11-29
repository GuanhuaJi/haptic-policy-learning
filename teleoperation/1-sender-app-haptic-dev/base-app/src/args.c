#include "args.h"

#include <stdlib.h>
#include <string.h>

const char *resolve_device_name(int argc, char **argv)
{
    int i;
    for (i = 1; i < argc; ++i)
    {
        if (strcmp(argv[i], "--frames") == 0 || strcmp(argv[i], "-n") == 0)
        {
            ++i;
            continue;
        }
        if (argv[i] != NULL && argv[i][0] != '\0' && argv[i][0] != '-')
        {
            return argv[i];
        }
    }
    return NULL;
}

long resolve_frame_count(int argc, char **argv)
{
    int i;
    for (i = 1; i < argc - 1; ++i)
    {
        if (strcmp(argv[i], "--frames") == 0 || strcmp(argv[i], "-n") == 0)
        {
            return strtol(argv[i + 1], NULL, 10);
        }
    }
    return 0;
}
