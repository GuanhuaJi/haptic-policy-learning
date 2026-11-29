#include "LowPassFilter.hpp"

#include <cmath>

namespace
{
    constexpr double kPi = 3.14159265358979323846;

    int clampOrder(int order)
    {
        if (order < 1) return 1;
        if (order > 2) return 2;
        return order;
    }
}

LowPassFilter::LowPassFilter()
{
    configure(lpf_config::kCutoffHz, lpf_config::kSampleHz, lpf_config::kOrder);
}

LowPassFilter::LowPassFilter(double cutoffHz, double sampleHz, int order)
{
    configure(cutoffHz, sampleHz, order);
}

void LowPassFilter::configure(double cutoffHz, double sampleHz, int order)
{
    mCutoffHz = cutoffHz;
    mSampleHz = sampleHz;
    mOrder = clampOrder(order);
    if (mOrder == 1) designFirstOrder();
    else             designSecondOrder();
    reset();
}

void LowPassFilter::designFirstOrder()
{
    /* Bilinear transform of H(s) = wc / (s + wc), with frequency pre-warping:
         K = tan(pi * fc / fs)
         b0 = b1 = K / (K + 1)
         a1 = (K - 1) / (K + 1) */
    double K = std::tan(kPi * mCutoffHz / mSampleHz);
    double norm = 1.0 / (K + 1.0);
    mB0 = K * norm;
    mB1 = K * norm;
    mB2 = 0.0;
    mA1 = (K - 1.0) * norm;
    mA2 = 0.0;
}

void LowPassFilter::designSecondOrder()
{
    /* 2nd-order Butterworth via bilinear transform with pre-warping.
       H(s) = wc^2 / (s^2 + sqrt(2)*wc*s + wc^2) maps to:
         K  = tan(pi * fc / fs), K2 = K^2
         norm = 1 / (1 + sqrt(2)*K + K^2)
         b0 = K^2 * norm,  b1 = 2*b0,  b2 = b0
         a1 = 2*(K^2 - 1) * norm
         a2 = (1 - sqrt(2)*K + K^2) * norm */
    double K  = std::tan(kPi * mCutoffHz / mSampleHz);
    double K2 = K * K;
    double sqrt2 = 1.41421356237309504880;
    double norm = 1.0 / (1.0 + sqrt2 * K + K2);
    mB0 = K2 * norm;
    mB1 = 2.0 * K2 * norm;
    mB2 = K2 * norm;
    mA1 = 2.0 * (K2 - 1.0) * norm;
    mA2 = (1.0 - sqrt2 * K + K2) * norm;
}

void LowPassFilter::reset()
{
    mX1 = mX2 = 0.0;
    mY1 = mY2 = 0.0;
}

void LowPassFilter::resetTo(double value)
{
    mX1 = mX2 = value;
    mY1 = mY2 = value;
}

double LowPassFilter::process(double x)
{
    double y = mB0 * x + mB1 * mX1 + mB2 * mX2 - mA1 * mY1 - mA2 * mY2;
    mX2 = mX1;
    mX1 = x;
    mY2 = mY1;
    mY1 = y;
    return y;
}
