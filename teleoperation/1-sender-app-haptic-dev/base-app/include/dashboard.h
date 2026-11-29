#ifndef BASE_APP_DASHBOARD_H
#define BASE_APP_DASHBOARD_H

#include "telemetry.h"

#define DASHBOARD_LINES 8

void enable_vt_processing(void);
void print_dashboard(const TelemetrySample *s, long frameNumber, int firstFrame);
void print_log_line(const TelemetrySample *s);

#endif /* BASE_APP_DASHBOARD_H */
