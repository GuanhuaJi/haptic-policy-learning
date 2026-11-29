#include "Renderer.hpp"

#include <cmath>
#include <cstdio>

#if defined(_WIN32)
#include <windows.h>
#endif

#include <GL/gl.h>
#include <GL/glu.h>
#include <GL/glut.h>

#include <HD/hd.h>

namespace
{
    /* World units: millimeters. */
    constexpr double kTrailFadeSeconds = 2.0;
    constexpr float kWorkspaceHalf = 100.0f;
    constexpr float kGridStep = 20.0f;
    constexpr float kPi = 3.14159265358979323846f;
}

void Renderer::applyClearColor() const
{
    glClearColor(0.075f, 0.082f, 0.098f, 1.0f);
}

void Renderer::init()
{
    applyClearColor();
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LEQUAL);

    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    glEnable(GL_LINE_SMOOTH);
    glHint(GL_LINE_SMOOTH_HINT, GL_NICEST);
    glHint(GL_PERSPECTIVE_CORRECTION_HINT, GL_NICEST);
}

void Renderer::resize(int width, int height)
{
    if (height <= 0) height = 1;
    mViewportW = width;
    mViewportH = height;
    glViewport(0, 0, width, height);
}

void Renderer::cameraReset() noexcept
{
    mCamYaw = 35.0f;
    mCamPitch = 22.0f;
    mCamDistance = 380.0f;
}

void Renderer::cameraDragStart(int x, int y) noexcept
{
    mDragging = true;
    mDragLastX = x;
    mDragLastY = y;
}

void Renderer::cameraDrag(int x, int y) noexcept
{
    if (!mDragging) return;
    float dx = static_cast<float>(x - mDragLastX);
    float dy = static_cast<float>(y - mDragLastY);
    mCamYaw += dx * 0.4f;
    mCamPitch += dy * 0.4f;
    if (mCamPitch > 88.0f) mCamPitch = 88.0f;
    if (mCamPitch < -88.0f) mCamPitch = -88.0f;
    mDragLastX = x;
    mDragLastY = y;
}

void Renderer::cameraZoom(int delta) noexcept
{
    float factor = (delta > 0) ? 0.9f : 1.1f;
    mCamDistance *= factor;
    if (mCamDistance < 60.0f) mCamDistance = 60.0f;
    if (mCamDistance > 1500.0f) mCamDistance = 1500.0f;
}

void Renderer::toggleGrid() noexcept
{
    mShowGrid = !mShowGrid;
}

void Renderer::applyCamera() const
{
    float yaw = mCamYaw * kPi / 180.0f;
    float pitch = mCamPitch * kPi / 180.0f;
    float r = mCamDistance;
    float cx = r * std::cos(pitch) * std::sin(yaw);
    float cy = r * std::sin(pitch);
    float cz = r * std::cos(pitch) * std::cos(yaw);

    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    gluPerspective(45.0,
                   static_cast<double>(mViewportW) / static_cast<double>(mViewportH),
                   1.0, 4000.0);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    gluLookAt(cx, cy, cz, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0);
}

void Renderer::drawGrid() const
{
    if (!mShowGrid) return;

    float extent = kWorkspaceHalf;
    float step = kGridStep;

    glLineWidth(1.0f);
    glBegin(GL_LINES);
    for (float v = -extent; v <= extent + 0.01f; v += step)
    {
        float a = (std::fabs(v) < 0.001f) ? 0.45f : 0.18f;
        glColor4f(0.6f, 0.65f, 0.75f, a);
        glVertex3f(-extent, 0.0f, v);
        glVertex3f(extent, 0.0f, v);
        glVertex3f(v, 0.0f, -extent);
        glVertex3f(v, 0.0f, extent);
    }
    glEnd();
}

void Renderer::drawAxes() const
{
    float L = kWorkspaceHalf * 1.05f;
    glLineWidth(2.5f);
    glBegin(GL_LINES);
    glColor4f(0.95f, 0.32f, 0.42f, 0.95f);
    glVertex3f(0.0f, 0.0f, 0.0f);
    glVertex3f(L, 0.0f, 0.0f);
    glColor4f(0.36f, 0.86f, 0.46f, 0.95f);
    glVertex3f(0.0f, 0.0f, 0.0f);
    glVertex3f(0.0f, L, 0.0f);
    glColor4f(0.42f, 0.66f, 1.0f, 0.95f);
    glVertex3f(0.0f, 0.0f, 0.0f);
    glVertex3f(0.0f, 0.0f, L);
    glEnd();
}

void Renderer::drawTrail(double now, const std::vector<TrajectoryPoint> &trail) const
{
    if (trail.size() < 2) return;

    /* Twisting ribbon: each trail sample contributes a width vector that lies in
       the world XZ plane and rotates with the stylus roll (gimbal[2]). As the
       wrist rolls, the ribbon's flat face sweeps through edge-on transitions,
       making rotation visually obvious. Two-tone edges (cyan top, magenta
       bottom) make the twist read clearly even when nearly edge-on. */
    constexpr float kRibbonHalfWidthMm = 6.0f;

    glDepthMask(GL_FALSE);

    glBegin(GL_TRIANGLE_STRIP);
    for (const auto &p : trail)
    {
        double age = now - p.timestamp;
        float a = static_cast<float>(1.0 - age / kTrailFadeSeconds);
        if (a < 0.0f) a = 0.0f;
        if (a > 1.0f) a = 1.0f;

        float c = std::cos(p.roll);
        float s = std::sin(p.roll);
        float wx =  kRibbonHalfWidthMm * c;
        float wz = -kRibbonHalfWidthMm * s;

        glColor4f(0.45f, 0.92f, 0.96f, a);
        glVertex3f(p.x + wx, p.y, p.z + wz);
        glColor4f(0.96f, 0.42f, 0.85f, a);
        glVertex3f(p.x - wx, p.y, p.z - wz);
    }
    glEnd();

    glDepthMask(GL_TRUE);

    glLineWidth(1.4f);
    glBegin(GL_LINE_STRIP);
    for (const auto &p : trail)
    {
        double age = now - p.timestamp;
        float a = static_cast<float>(1.0 - age / kTrailFadeSeconds);
        if (a < 0.0f) a = 0.0f;
        if (a > 1.0f) a = 1.0f;
        glColor4f(1.0f, 1.0f, 1.0f, a * 0.55f);
        glVertex3f(p.x, p.y, p.z);
    }
    glEnd();
}

void Renderer::drawHead(float x, float y, float z) const
{
    glPushMatrix();
    glTranslatef(x, y, z);
    glColor4f(0.45f, 0.95f, 1.0f, 0.95f);
    glutSolidCube(3.5);
    glPopMatrix();
}

void Renderer::drawForceArrow(std::array<float, 3> head,
                              std::array<double, 3> force) const
{
    double mag = std::sqrt(force[0] * force[0] +
                           force[1] * force[1] +
                           force[2] * force[2]);
    if (mag < 0.05) return; /* below ~50 mN, skip to avoid jittery clutter */

    /* 25 mm per N, so the haptic cap (3 N) maps to a ~75 mm arrow that's
       readable but never escapes the workspace box. */
    constexpr double kMmPerN = 25.0;
    double scale = kMmPerN;
    double tx = head[0] + force[0] * scale;
    double ty = head[1] + force[1] * scale;
    double tz = head[2] + force[2] * scale;

    /* Color ramp: green at 0 N, yellow at 1.5 N, red at 3 N (the cap). */
    double t = mag / 3.0;
    if (t > 1.0) t = 1.0;
    float r, g, b;
    if (t < 0.5f)
    {
        float u = static_cast<float>(t / 0.5);
        r = u;          g = 1.0f;       b = 0.2f;
    }
    else
    {
        float u = static_cast<float>((t - 0.5) / 0.5);
        r = 1.0f;       g = 1.0f - u;   b = 0.15f * (1.0f - u);
    }

    /* Shaft. */
    glLineWidth(3.5f);
    glColor4f(r, g, b, 0.95f);
    glBegin(GL_LINES);
    glVertex3f(head[0], head[1], head[2]);
    glVertex3f(static_cast<float>(tx),
               static_cast<float>(ty),
               static_cast<float>(tz));
    glEnd();

    /* Arrowhead: four short fins fanning back from the tip. Compute two
       perpendicular axes (right, up) using a stable up reference. */
    double dx = force[0] / mag;
    double dy = force[1] / mag;
    double dz = force[2] / mag;
    double ux = 0.0, uy = 1.0, uz = 0.0;
    if (std::fabs(dy) > 0.95) { ux = 1.0; uy = 0.0; uz = 0.0; }
    /* right = dir x up */
    double rx = dy * uz - dz * uy;
    double ry = dz * ux - dx * uz;
    double rz = dx * uy - dy * ux;
    double rl = std::sqrt(rx * rx + ry * ry + rz * rz);
    if (rl < 1e-6) return;
    rx /= rl; ry /= rl; rz /= rl;
    /* recompute up = right x dir for orthogonality */
    ux = ry * dz - rz * dy;
    uy = rz * dx - rx * dz;
    uz = rx * dy - ry * dx;

    constexpr double kHeadLenMm = 6.0;
    constexpr double kHeadHalfWidthMm = 2.5;
    double bx = tx - dx * kHeadLenMm;
    double by = ty - dy * kHeadLenMm;
    double bz = tz - dz * kHeadLenMm;

    glLineWidth(2.5f);
    glBegin(GL_LINES);
    /* +right fin */
    glVertex3f(static_cast<float>(tx),
               static_cast<float>(ty),
               static_cast<float>(tz));
    glVertex3f(static_cast<float>(bx + rx * kHeadHalfWidthMm),
               static_cast<float>(by + ry * kHeadHalfWidthMm),
               static_cast<float>(bz + rz * kHeadHalfWidthMm));
    /* -right fin */
    glVertex3f(static_cast<float>(tx),
               static_cast<float>(ty),
               static_cast<float>(tz));
    glVertex3f(static_cast<float>(bx - rx * kHeadHalfWidthMm),
               static_cast<float>(by - ry * kHeadHalfWidthMm),
               static_cast<float>(bz - rz * kHeadHalfWidthMm));
    /* +up fin */
    glVertex3f(static_cast<float>(tx),
               static_cast<float>(ty),
               static_cast<float>(tz));
    glVertex3f(static_cast<float>(bx + ux * kHeadHalfWidthMm),
               static_cast<float>(by + uy * kHeadHalfWidthMm),
               static_cast<float>(bz + uz * kHeadHalfWidthMm));
    /* -up fin */
    glVertex3f(static_cast<float>(tx),
               static_cast<float>(ty),
               static_cast<float>(tz));
    glVertex3f(static_cast<float>(bx - ux * kHeadHalfWidthMm),
               static_cast<float>(by - uy * kHeadHalfWidthMm),
               static_cast<float>(bz - uz * kHeadHalfWidthMm));
    glEnd();
}

void Renderer::drawTarget(std::array<double, 3> target) const
{
    glPushMatrix();
    glTranslatef(static_cast<float>(target[0]),
                 static_cast<float>(target[1]),
                 static_cast<float>(target[2]));
    glColor4f(1.0f, 0.95f, 0.3f, 0.95f);
    glutSolidSphere(3.0, 16, 12);

    glLineWidth(1.4f);
    glColor4f(1.0f, 0.9f, 0.4f, 0.65f);
    glutWireSphere(5.5, 12, 8);
    glPopMatrix();
}

void Renderer::drawSpringLine(std::array<float, 3> head,
                              std::array<double, 3> target,
                              bool active) const
{
    glLineWidth(1.6f);
    glEnable(GL_LINE_STIPPLE);
    glLineStipple(1, 0x00FF);
    /* Bright cyan when force is actually flowing; dim grey when in FREE mode
       so the operator can see the geometry without thinking force is on. */
    if (active)
    {
        glColor4f(0.85f, 0.95f, 1.0f, 0.7f);
    }
    else
    {
        glColor4f(0.6f, 0.6f, 0.65f, 0.35f);
    }
    glBegin(GL_LINES);
    glVertex3f(head[0], head[1], head[2]);
    glVertex3f(static_cast<float>(target[0]),
               static_cast<float>(target[1]),
               static_cast<float>(target[2]));
    glEnd();
    glDisable(GL_LINE_STIPPLE);
}

void Renderer::drawText2D(int x, int y, const std::string &text,
                          float r, float g, float b, float a) const
{
    glMatrixMode(GL_PROJECTION);
    glPushMatrix();
    glLoadIdentity();
    gluOrtho2D(0, mViewportW, 0, mViewportH);

    glMatrixMode(GL_MODELVIEW);
    glPushMatrix();
    glLoadIdentity();

    glDisable(GL_DEPTH_TEST);
    glColor4f(r, g, b, a);
    glRasterPos2i(x, y);
    for (char ch : text)
    {
        glutBitmapCharacter(GLUT_BITMAP_HELVETICA_12, ch);
    }
    glEnable(GL_DEPTH_TEST);

    glPopMatrix();
    glMatrixMode(GL_PROJECTION);
    glPopMatrix();
    glMatrixMode(GL_MODELVIEW);
}

void Renderer::drawAxisLabels() const
{
    GLdouble model[16];
    GLdouble proj[16];
    GLint view[4];
    GLdouble wx, wy, wz;
    float L = kWorkspaceHalf * 1.08f;

    glGetDoublev(GL_MODELVIEW_MATRIX, model);
    glGetDoublev(GL_PROJECTION_MATRIX, proj);
    glGetIntegerv(GL_VIEWPORT, view);

    if (gluProject(L, 0.0, 0.0, model, proj, view, &wx, &wy, &wz))
    {
        drawText2D(static_cast<int>(wx) + 4, static_cast<int>(wy), "X", 0.95f, 0.32f, 0.42f, 0.95f);
    }
    if (gluProject(0.0, L, 0.0, model, proj, view, &wx, &wy, &wz))
    {
        drawText2D(static_cast<int>(wx) + 4, static_cast<int>(wy), "Y", 0.36f, 0.86f, 0.46f, 0.95f);
    }
    if (gluProject(0.0, 0.0, L, model, proj, view, &wx, &wy, &wz))
    {
        drawText2D(static_cast<int>(wx) + 4, static_cast<int>(wy), "Z", 0.42f, 0.66f, 1.0f, 0.95f);
    }
}

void Renderer::drawForceMagnitudeCharts(std::array<double, 3> relayForce,
                                        const UdpRxStatus &rx,
                                        bool forceFlowing) const
{
    /* Two magnitude strip charts on the right edge: robot F/T force received
       over UDP, and haptic relay force after bias/remap/gain/shaping. */

    constexpr int kPanelMarginX = 16;
    constexpr int kPanelMarginY = 16;
    constexpr int kPanelW       = 420;
    constexpr int kRobotChartH  = 320;
    constexpr int kRelayChartH  = 95;
    constexpr int kChartGap     = 14;
    constexpr int kTitleH       = 24;
    constexpr float kRobotForceCap = 8.0f; /* robot sensor display scale, N */
    constexpr float kRobotForceTargetN = 3.0f; /* horizontal target line, N */
    constexpr float kRelayForceCap = 3.0f;  /* relay display scale, N */

    const int panelLeft  = mViewportW - kPanelW - kPanelMarginX;
    const int panelRight = mViewportW - kPanelMarginX;
    const int titleTopY  = mViewportH - kPanelMarginY;

    glMatrixMode(GL_PROJECTION);
    glPushMatrix();
    glLoadIdentity();
    gluOrtho2D(0, mViewportW, 0, mViewportH);
    glMatrixMode(GL_MODELVIEW);
    glPushMatrix();
    glLoadIdentity();
    glDisable(GL_DEPTH_TEST);

    const char *labels[2] = {"Robot |F|", "Relay |F|"};
    float caps[2] = {kRobotForceCap, kRelayForceCap};
    int chartHeights[2] = {kRobotChartH, kRelayChartH};
    float colors[2][3] = {
        {0.42f, 0.66f, 1.00f},
        {1.00f, 0.74f, 0.22f},
    };
    const std::deque<float> *histories[2] = {
        &mRobotForceMagHistory,
        &mRelayForceMagHistory,
    };

    for (int chart = 0; chart < 2; ++chart)
    {
        const int chartTopY    = chart == 0
                                   ? titleTopY - kTitleH
                                   : titleTopY - kTitleH - kRobotChartH - kChartGap;
        const int chartH       = chartHeights[chart];
        const int chartBottomY = chartTopY - chartH;
        const int chartInset   = 6;

        /* Background. */
        glBegin(GL_QUADS);
        glColor4f(0.10f, 0.12f, 0.16f, 0.78f);
        glVertex2i(panelLeft,  chartBottomY);
        glVertex2i(panelRight, chartBottomY);
        glVertex2i(panelRight, chartTopY);
        glVertex2i(panelLeft,  chartTopY);
        glEnd();

        /* Border. */
        glLineWidth(1.0f);
        glColor4f(0.40f, 0.45f, 0.55f, 0.7f);
        glBegin(GL_LINE_LOOP);
        glVertex2i(panelLeft,  chartBottomY);
        glVertex2i(panelRight, chartBottomY);
        glVertex2i(panelRight, chartTopY);
        glVertex2i(panelLeft,  chartTopY);
        glEnd();

        /* 25/50/75% gridlines (faint). */
        glColor4f(0.4f, 0.45f, 0.55f, 0.35f);
        glBegin(GL_LINES);
        for (int g = 1; g <= 3; ++g)
        {
            float gy = static_cast<float>(chartTopY - chartInset)
                       - (static_cast<float>(g) / 4.0f)
                         * static_cast<float>(chartH - 2 * chartInset);
            glVertex2f(static_cast<float>(panelLeft  + 1), gy);
            glVertex2f(static_cast<float>(panelRight - 1), gy);
        }
        glEnd();

        /* Zero baseline. */
        glColor4f(0.6f, 0.65f, 0.75f, 0.7f);
        glBegin(GL_LINES);
        glVertex2i(panelLeft  + 1, chartBottomY + chartInset);
        glVertex2i(panelRight - 1, chartBottomY + chartInset);
        glEnd();

        /* Robot-force target line. */
        if (chart == 0 && kRobotForceTargetN > 0.0f)
        {
            float target = kRobotForceTargetN;
            if (target < 0.0f) target = 0.0f;
            if (target > caps[chart]) target = caps[chart];
            float y = static_cast<float>(chartBottomY + chartInset)
                      + (target / caps[chart]) * static_cast<float>(chartH - 2 * chartInset);
            glLineWidth(1.3f);
            glColor4f(1.0f, 0.35f, 0.35f, 0.85f);
            glBegin(GL_LINES);
            glVertex2f(static_cast<float>(panelLeft + 1), y);
            glVertex2f(static_cast<float>(panelRight - 1), y);
            glEnd();
        }

        /* Trace. */
        const std::deque<float> &history = *histories[chart];
        if (history.size() >= 2)
        {
            const float r = colors[chart][0];
            const float g = colors[chart][1];
            const float b = colors[chart][2];
            const float alpha = (chart == 0 || forceFlowing) ? 0.95f : 0.55f;
            glLineWidth(1.6f);
            glColor4f(r, g, b, alpha);
            glBegin(GL_LINE_STRIP);
            const std::size_t N = history.size();
            const float plotL = static_cast<float>(panelLeft + 2);
            const float plotW = static_cast<float>(panelRight - panelLeft - 4);
            const float cap = caps[chart];
            for (std::size_t i = 0; i < N; ++i)
            {
                float t = static_cast<float>(i) / static_cast<float>(N - 1);
                float x = plotL + t * plotW;
                float v = history[i];
                if (v > cap) v = cap;
                if (v < 0.0f) v = 0.0f;
                float y = static_cast<float>(chartBottomY + chartInset)
                          + (v / cap) * static_cast<float>(chartH - 2 * chartInset);
                glVertex2f(x, y);
            }
            glEnd();
        }
    }

    glEnable(GL_DEPTH_TEST);
    glPopMatrix();
    glMatrixMode(GL_PROJECTION);
    glPopMatrix();
    glMatrixMode(GL_MODELVIEW);

    /* Title + per-axis label/value text drawn after restoring matrices, so
       drawText2D can manage its own ortho state without conflict. */
    char titleBuf[160];
    std::snprintf(titleBuf, sizeof(titleBuf),
                  "Force magnitudes  (last %.1fs)%s",
                  static_cast<double>(kForceHistorySize) / 60.0,
                  forceFlowing ? "" : "  [gated off]");
    drawText2D(panelLeft + 6, titleTopY - 14, titleBuf,
               0.85f, 0.88f, 0.92f, 0.95f);

    double relayMag = std::sqrt(relayForce[0] * relayForce[0] +
                                relayForce[1] * relayForce[1] +
                                relayForce[2] * relayForce[2]);
    double robotMag = rx.fresh
                        ? std::sqrt(rx.Fx * rx.Fx + rx.Fy * rx.Fy + rx.Fz * rx.Fz)
                        : 0.0;
    double values[2] = {robotMag, relayMag};

    for (int chart = 0; chart < 2; ++chart)
    {
        const int chartTopY = chart == 0
                                ? titleTopY - kTitleH
                                : titleTopY - kTitleH - kRobotChartH - kChartGap;
        char valueBuf[64];
        std::snprintf(valueBuf, sizeof(valueBuf),
                      "%s = %5.2f N / %.0f", labels[chart], values[chart], caps[chart]);
        float a = (chart == 0 || forceFlowing) ? 0.95f : 0.6f;
        drawText2D(panelLeft + 6, chartTopY - 14, valueBuf,
                   colors[chart][0], colors[chart][1], colors[chart][2], a);
        if (chart == 0)
        {
            char targetBuf[64];
            std::snprintf(targetBuf, sizeof(targetBuf),
                          "target = %.1f N", kRobotForceTargetN);
            drawText2D(panelRight - 110, chartTopY - 14, targetBuf,
                       1.0f, 0.45f, 0.45f, 0.95f);
        }
    }
}

void Renderer::drawHud(double now,
                       std::optional<std::array<float, 3>> head,
                       std::array<float, 3> velocity,
                       std::array<float, 3> gimbal,
                       const std::array<double, 16> &transform,
                       const std::array<double, 3> &eulerXYZ,
                       double udpYawDeg,
                       std::array<double, 3> commandedForce,
                       bool forceEnabled,
                       double forceStep,
                       std::array<double, 3> attractTarget,
                       double attractK,
                       double attractDistance,
                       bool pullMode,
                       std::array<double, 3> relayForce,
                       bool baseFrameCompEnabled,
                       const UdpRxStatus &rx,
                       bool valid) const
{
    char posLine[160];
    char velLine[160];
    char gimbalLine[160];
    const char *posHeader = head.has_value() ? "Position rel. origin (mm)"
                                             : "Waiting for first sample...";
    if (head.has_value())
    {
        std::snprintf(posLine, sizeof(posLine),
                      "x=%+8.2f   y=%+8.2f   z=%+8.2f",
                      (*head)[0], (*head)[1], (*head)[2]);
        double speed = std::sqrt(static_cast<double>(velocity[0]) * velocity[0] +
                                 static_cast<double>(velocity[1]) * velocity[1] +
                                 static_cast<double>(velocity[2]) * velocity[2]);
        std::snprintf(velLine, sizeof(velLine),
                      "vx=%+7.1f vy=%+7.1f vz=%+7.1f  |v|=%6.1f mm/s",
                      velocity[0], velocity[1], velocity[2], speed);
        constexpr float kRadToDeg = 57.29577951308232f;
        std::snprintf(gimbalLine, sizeof(gimbalLine),
                      "yaw=%+7.1f  pitch=%+7.1f  roll=%+7.1f deg",
                      gimbal[0] * kRadToDeg,
                      gimbal[1] * kRadToDeg,
                      gimbal[2] * kRadToDeg);
    }
    else
    {
        posLine[0] = '\0';
        velLine[0] = '\0';
        gimbalLine[0] = '\0';
    }

    char forceHeader[64];
    char forceLine[160];
    double fmag = std::sqrt(commandedForce[0] * commandedForce[0] +
                            commandedForce[1] * commandedForce[1] +
                            commandedForce[2] * commandedForce[2]);
    std::snprintf(forceHeader, sizeof(forceHeader),
                  "Commanded force [%s]   step=%.2fN",
                  forceEnabled ? "OUTPUT ON" : "output off",
                  forceStep);
    std::snprintf(forceLine, sizeof(forceLine),
                  "fx=%+6.2f  fy=%+6.2f  fz=%+6.2f   |F|=%5.2f / 3.00 N",
                  commandedForce[0], commandedForce[1], commandedForce[2], fmag);

    char attractLine[260];
    /* (toggle: T) hint is shown only when T actually does something --
       i.e., while the pedal is held. With the pedal up, T is locked as
       a safety precaution, so the hint is suppressed. */
    const char *hapticState;
    if (!pullMode)        hapticState = "FREE (toggle: T)";
    else if (!valid)      hapticState = "armed (pedal up)";
    else                  hapticState = "ACTIVE (toggle: T)";
    std::snprintf(attractLine, sizeof(attractLine),
                  "Haptic: %s  target=(%+5.1f, %+5.1f, %+5.1f) mm  "
                  "dist=%5.1f mm  k=%.3f N/mm",
                  hapticState,
                  attractTarget[0], attractTarget[1], attractTarget[2],
                  attractDistance, attractK);

    const char *help =
        "Arrows: fx/fy   PgUp/PgDn: fz   F: toggle output   T: pull mode   "
        "Y: F/T relay   B: base comp   0: zero   [/]: step   Drag: rotate   Wheel: zoom   R: cam reset   G: grid   "
        "SPACE: clear   S: re-zero origin   Q/Esc: quit";

    drawText2D(16, mViewportH - 22, posHeader, 0.85f, 0.88f, 0.92f, 0.95f);
    if (posLine[0])
    {
        drawText2D(16, mViewportH - 40, posLine, 0.55f, 0.92f, 0.96f, 0.95f);
    }
    if (velLine[0])
    {
        drawText2D(16, mViewportH - 58, velLine, 0.65f, 0.78f, 0.92f, 0.85f);
    }
    if (gimbalLine[0])
    {
        drawText2D(16, mViewportH - 76, gimbalLine, 0.95f, 0.78f, 0.92f, 0.95f);
    }

    /* Debug: rotation 3x3 from HD_CURRENT_TRANSFORM (column-major).
       transform[col*4 + row] -> row-major R[row][col] readout. */
    char rotHeader[96];
    char rotRow0[160];
    char rotRow1[160];
    char rotRow2[160];
    std::snprintf(rotHeader, sizeof(rotHeader),
                  "Rotation R (HD_CURRENT_TRANSFORM, col-major)");
    std::snprintf(rotRow0, sizeof(rotRow0),
                  "R = [ %+7.4f  %+7.4f  %+7.4f ]",
                  transform[0], transform[4], transform[8]);
    std::snprintf(rotRow1, sizeof(rotRow1),
                  "    [ %+7.4f  %+7.4f  %+7.4f ]",
                  transform[1], transform[5], transform[9]);
    std::snprintf(rotRow2, sizeof(rotRow2),
                  "    [ %+7.4f  %+7.4f  %+7.4f ]",
                  transform[2], transform[6], transform[10]);
    drawText2D(16, mViewportH - 100, rotHeader, 0.85f, 0.88f, 0.92f, 0.95f);
    drawText2D(16, mViewportH - 118, rotRow0, 0.78f, 0.95f, 0.78f, 0.95f);
    drawText2D(16, mViewportH - 136, rotRow1, 0.78f, 0.95f, 0.78f, 0.95f);
    drawText2D(16, mViewportH - 154, rotRow2, 0.78f, 0.95f, 0.78f, 0.95f);

    /* Intrinsic Euler XYZ (radians) extracted upstream from the same transform.
       Displayed here in degrees. UDP TX sends the pedal-relative haptic rz
       delta. */
    constexpr double kRadToDeg = 57.29577951308232;
    char eulerLine[160];
    std::snprintf(eulerLine, sizeof(eulerLine),
                  "Euler XYZ (intrinsic): rx=%+7.2f  ry=%+7.2f  rz=%+7.2f deg",
                  eulerXYZ[0] * kRadToDeg,
                  eulerXYZ[1] * kRadToDeg,
                  eulerXYZ[2] * kRadToDeg);
    drawText2D(16, mViewportH - 174, eulerLine, 0.78f, 0.95f, 0.78f, 0.95f);

    float headerR = forceEnabled ? 1.0f : 0.78f;
    float headerG = forceEnabled ? 0.55f : 0.78f;
    float headerB = forceEnabled ? 0.45f : 0.82f;
    drawText2D(16, mViewportH - 202, forceHeader, headerR, headerG, headerB, 0.95f);
    drawText2D(16, mViewportH - 220, forceLine, 0.95f, 0.85f, 0.55f, 0.95f);

    /* FREE (T) = orange, armed = soft cyan, ACTIVE = bright yellow-green
       to mirror the "valid" state used by the UDP TX line. */
    float aR, aG, aB;
    if (!pullMode)         { aR = 1.0f;  aG = 0.7f;  aB = 0.35f; }
    else if (!valid)       { aR = 0.45f; aG = 0.85f; aB = 0.95f; }
    else                   { aR = 0.55f; aG = 1.0f;  aB = 0.45f; }
    drawText2D(16, mViewportH - 244, attractLine, aR, aG, aB, 0.95f);

    /* Relay force in haptic frame (post FANUC->haptic remap and scaling).
       Shown gated-off-grey if pedal/T blocks the actual application, so the
       operator can see "what would be felt" vs "what is being felt now". */
    bool forceFlowingHud = pullMode && valid;
    double rmag = std::sqrt(relayForce[0] * relayForce[0] +
                            relayForce[1] * relayForce[1] +
                            relayForce[2] * relayForce[2]);
    char relayLine[260];
    std::snprintf(relayLine, sizeof(relayLine),
                  "Relay F=(%+5.2f, %+5.2f, %+5.2f) N  |F|=%4.2f / 3.00 N  base-comp=%s (B)%s",
                  relayForce[0], relayForce[1], relayForce[2], rmag,
                  baseFrameCompEnabled ? "ON" : "OFF",
                  forceFlowingHud ? "" : "  [gated off]");
    if (forceFlowingHud)
    {
        /* Same green/yellow/red ramp as the 3D arrow so the two are linked. */
        double tt = rmag / 3.0;
        if (tt > 1.0) tt = 1.0;
        float rR, rG, rB;
        if (tt < 0.5)
        {
            float u = static_cast<float>(tt / 0.5);
            rR = u;     rG = 1.0f;       rB = 0.2f;
        }
        else
        {
            float u = static_cast<float>((tt - 0.5) / 0.5);
            rR = 1.0f;  rG = 1.0f - u;   rB = 0.15f * (1.0f - u);
        }
        drawText2D(16, mViewportH - 262, relayLine, rR, rG, rB, 0.95f);
    }
    else
    {
        drawText2D(16, mViewportH - 262, relayLine, 0.6f, 0.6f, 0.65f, 0.85f);
    }

    /* UDP RX from the Ubuntu admittance controller. Same wire format as
       UDP TX: "t,x,y,z,roll,valid". Drives the attractor target when fresh,
       falls back to (0,0,0) when stale or missing. */
    char rxLine[360];
    if (!rx.everReceived)
    {
        std::snprintf(rxLine, sizeof(rxLine), "UDP RX  (no packet yet)");
    }
    else
    {
        std::snprintf(rxLine, sizeof(rxLine),
                      "UDP RX  t=%.3fs  x=%+8.2f  y=%+8.2f  z=%+8.2f mm  "
                      "roll=%+7.2f deg  F=(%+6.2f, %+6.2f, %+6.2f) N  "
                      "T=(%+5.2f, %+5.2f, %+5.2f) Nm  valid=%d%s",
                      rx.t, rx.x_mm, rx.y_mm, rx.z_mm,
                      rx.roll_deg,
                      rx.Fx, rx.Fy, rx.Fz,
                      rx.Tx, rx.Ty, rx.Tz,
                      rx.valid,
                      rx.fresh ? "" : "  [stale]");
    }
    if (rx.fresh)
    {
        drawText2D(16, 56, rxLine, 0.55f, 0.85f, 1.00f, 1.00f);
    }
    else
    {
        drawText2D(16, 56, rxLine, 0.65f, 0.65f, 0.75f, 0.85f);
    }

    /* Mirror exactly what UdpSender ships out as "t,x,y,z,rz,valid\n",
       where rz is the pedal-relative haptic yaw delta. */
    char udpLine[220];
    if (head.has_value())
    {
        std::snprintf(udpLine, sizeof(udpLine),
                      "UDP TX  t=%.3fs  x=%+8.2f  y=%+8.2f  z=%+8.2f mm  rz=%+7.2f deg  valid=%d",
                      now, (*head)[0], (*head)[1], (*head)[2],
                      udpYawDeg, valid ? 1 : 0);
    }
    else
    {
        std::snprintf(udpLine, sizeof(udpLine), "UDP TX  (no sample yet)  valid=%d", valid ? 1 : 0);
    }
    /* Bright green while the pedal is held; dim grey-green otherwise so the
       active gesture window is obvious at a glance. */
    if (valid)
    {
        drawText2D(16, 38, udpLine, 0.45f, 1.00f, 0.55f, 1.00f);
    }
    else
    {
        drawText2D(16, 38, udpLine, 0.55f, 0.75f, 0.65f, 0.85f);
    }

    drawText2D(16, 16, help, 0.55f, 0.6f, 0.7f, 0.85f);
}

void Renderer::display(double now,
                       std::optional<std::array<float, 3>> head,
                       std::array<float, 3> velocity,
                       std::array<float, 3> gimbal,
                       const std::array<double, 16> &transform,
                       const std::array<double, 3> &eulerXYZ,
                       double udpYawDeg,
                       const std::vector<TrajectoryPoint> &trail,
                       std::array<double, 3> commandedForce,
                       bool forceEnabled,
                       double forceStep,
                       std::array<double, 3> attractTarget,
                       double attractK,
                       bool pullMode,
                       std::array<double, 3> relayForce,
                       bool baseFrameCompEnabled,
                       const UdpRxStatus &rx,
                       bool valid)
{
    applyClearColor();
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    applyCamera();

    double dist = 0.0;
    if (head.has_value())
    {
        double dx = attractTarget[0] - static_cast<double>((*head)[0]);
        double dy = attractTarget[1] - static_cast<double>((*head)[1]);
        double dz = attractTarget[2] - static_cast<double>((*head)[2]);
        dist = std::sqrt(dx * dx + dy * dy + dz * dz);
    }

    bool forceFlowing = pullMode && valid;

    drawGrid();
    drawAxes();
    drawTarget(attractTarget);
    if (head.has_value())
    {
        drawSpringLine(*head, attractTarget, forceFlowing);
    }
    drawTrail(now, trail);
    if (head.has_value()) drawHead((*head)[0], (*head)[1], (*head)[2]);

    /* Force vector: only render when force is actually flowing to the
       device, so the arrow truly reflects what the operator feels. */
    if (forceFlowing && head.has_value())
    {
        drawForceArrow(*head, relayForce);
    }

    drawAxisLabels();

    /* Push the latest force-magnitude samples for the strip-chart panel before
       drawing it, so the rightmost point on the chart is the value the
       system is seeing/applying right now. */
    double robotMag = rx.fresh
                        ? std::sqrt(rx.Fx * rx.Fx + rx.Fy * rx.Fy + rx.Fz * rx.Fz)
                        : 0.0;
    double relayMag = std::sqrt(relayForce[0] * relayForce[0] +
                                relayForce[1] * relayForce[1] +
                                relayForce[2] * relayForce[2]);
    mRobotForceMagHistory.push_back(static_cast<float>(robotMag));
    mRelayForceMagHistory.push_back(static_cast<float>(relayMag));
    while (mRobotForceMagHistory.size() > kForceHistorySize)
    {
        mRobotForceMagHistory.pop_front();
    }
    while (mRelayForceMagHistory.size() > kForceHistorySize)
    {
        mRelayForceMagHistory.pop_front();
    }

    drawHud(now, head, velocity, gimbal, transform, eulerXYZ, udpYawDeg,
            commandedForce, forceEnabled, forceStep,
            attractTarget, attractK, dist, pullMode, relayForce,
            baseFrameCompEnabled, rx, valid);
    drawForceMagnitudeCharts(relayForce, rx, forceFlowing);
}
