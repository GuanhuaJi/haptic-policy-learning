#pragma once

/* Discrete-time IIR low-pass filter (Butterworth, bilinear transform with
   pre-warping). One instance filters one scalar channel; allocate one per
   axis (Fx, Fy, Fz, Tx, Ty, Tz) when smoothing the FANUC F/T stream.

   Tune the filter from the constants in `lpf_config` below — order, cutoff
   frequency, and the assumed packet rate from Ubuntu. The defaults (2nd
   order Butterworth, 5 Hz cutoff) match the noise profile of the FANUC
   force/torque feed seen at the haptic GUI. */

namespace lpf_config
{
    /* Filter order. Supported values: 1 or 2.
       Order 2 gives a steeper rolloff (-40 dB/dec) at the cost of slightly
       more group delay. */
    constexpr int kOrder = 2;

    /* -3 dB cutoff frequency in Hz. */
    constexpr double kCutoffHz = 5.0;

    /* Sample rate the filter is designed for, in Hz. Must match the rate at
       which `process()` is called -- i.e., the rate the Ubuntu admittance
       controller emits UDP packets. If the upstream rate changes, retune
       this value or the cutoff will shift. */
    constexpr double kSampleHz = 125.0;
}

class LowPassFilter
{
public:
    /* Construct with the defaults from `lpf_config`. */
    LowPassFilter();

    /* Construct with explicit parameters. `order` is clamped to [1, 2]. */
    LowPassFilter(double cutoffHz, double sampleHz, int order);

    /* Re-design the filter and clear the state buffers. */
    void configure(double cutoffHz, double sampleHz, int order);

    /* Zero the delay-line state. The next process() call will ramp from 0. */
    void reset();

    /* Pre-load the delay line with `value` so the next process() output
       starts at `value` instead of 0. Use this on the first incoming sample
       to suppress the startup transient. */
    void resetTo(double value);

    /* Run one sample through the filter and return the filtered output. */
    double process(double x);

    int order() const noexcept { return mOrder; }
    double cutoffHz() const noexcept { return mCutoffHz; }
    double sampleHz() const noexcept { return mSampleHz; }

private:
    void designFirstOrder();
    void designSecondOrder();

    int mOrder = lpf_config::kOrder;
    double mCutoffHz = lpf_config::kCutoffHz;
    double mSampleHz = lpf_config::kSampleHz;

    /* Direct-form-I biquad coefficients (a0 normalized to 1):
         y[n] = b0*x[n] + b1*x[n-1] + b2*x[n-2] - a1*y[n-1] - a2*y[n-2]
       For order 1 the b2 / a2 / x[n-2] / y[n-2] terms are zero. */
    double mB0 = 1.0, mB1 = 0.0, mB2 = 0.0;
    double mA1 = 0.0, mA2 = 0.0;

    double mX1 = 0.0, mX2 = 0.0;
    double mY1 = 0.0, mY2 = 0.0;
};
