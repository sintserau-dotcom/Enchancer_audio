package com.enchancer.audio.dsp

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin

/**
 * Windowed-sinc resampling, ported from `android/reference/resample.py`.
 *
 * The desktop app resamples with librosa/soxr, which is excellent but cannot be
 * reproduced sample for sample on another platform: its output depends on how
 * the polyphase filter orders its multiplications. This implementation is the
 * one that can be verified against a reference, because every output sample is
 * a sum of a fixed number of terms in a fixed order.
 *
 * Two measured properties make it worth using rather than a cheap
 * interpolator:
 *
 * - passband 48->44.1 kHz: 18 kHz at -0.3 dB, so nothing dulls;
 * - stopband 48->22.05 kHz: 15 kHz at -32 dB, so nothing folds back.
 *
 * A plain linear interpolation fails the second one badly: everything above the
 * new Nyquist rate folds into the audible band as a whistle.
 */
class Resampler(
    private val sourceRate: Int,
    private val targetRate: Int,
    private val halfWidth: Int = HALF_WIDTH,
    attenuationDb: Double = 90.0,
) {
    init {
        require(sourceRate > 0 && targetRate > 0) { "sample rates must be positive" }
        require(halfWidth >= 1) { "half_width must be at least 1" }
    }

    val ratio: Double = targetRate.toDouble() / sourceRate

    /**
     * Passband edge as a fraction of the source Nyquist rate.
     *
     * 3 % is enough to keep the transition band off the audible top octave
     * while leaving 15-18 kHz almost untouched at 48->44.1 kHz. 21 % was tried
     * first and cost 12 dB at 18 kHz, which is audible as dulled air.
     */
    private val guard: Double = if (attenuationDb > 40.0) 0.03 else 0.0
    private val cutoff: Double = min(1.0, ratio * (1.0 - guard))

    /**
     * DC gain of the windowed kernel.
     *
     * A Hann window on a sinc spreads its weight, so the taps sum to about
     * 0.844 rather than 1. Without this factor every resampled file would come
     * out 1.5 dB quieter than it went in - a silent change nobody asked for.
     */
    private val gain: Double = 1.0 / (-halfWidth..halfWidth).sumOf { shape(it.toDouble()) }

    private fun sinc(x: Double): Double =
        if (x == 0.0) 1.0 else sin(PI * x) / (PI * x)

    /**
     * Uncompensated windowed sinc.
     *
     * The argument is the distance in source samples, and the kernel is
     * `sinc(distance * bandwidth)`: the sinc stretches out when the bandwidth
     * is small, which is how a low-pass filter is built. An earlier version
     * divided by the cutoff instead of multiplying, which *narrowed* the kernel -
     * the filter passed everything and removed nothing.
     */
    private fun shape(distance: Double): Double {
        val x = distance * cutoff
        if (abs(x) > halfWidth) return 0.0
        val window = 0.5 + 0.5 * cos(PI * x / halfWidth)
        return cutoff * sinc(x) * window
    }

    private fun kernel(distance: Double): Double = gain * shape(distance)

    /** Resample [samples]; the output length is rounded to the nearest sample. */
    fun process(samples: FloatArray): FloatArray {
        if (samples.isEmpty()) return FloatArray(0)
        val outCount = (samples.size * ratio).roundToInt()
        val step = sourceRate.toDouble() / targetRate
        val last = samples.size - 1
        return FloatArray(outCount) { index ->
            val position = index * step
            val base = kotlin.math.floor(position).toInt()
            var accumulator = 0.0
            for (tap in base - halfWidth + 1..base + halfWidth) {
                // Clamp at the edges instead of treating the signal as zero:
                // zero-padding produces a fade-in that shows up as a spurious
                // attack at the start of every file, and the room measurement
                // would read that attack as a room.
                val clamped = when {
                    tap < 0 -> 0
                    tap > last -> last
                    else -> tap
                }
                accumulator += samples[clamped] * kernel(position - tap)
            }
            accumulator.toFloat()
        }
    }
}

const val HALF_WIDTH = 8
