package com.enchancer.audio.dsp

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

/**
 * Transparent peak limiting, ported from `core/limiter.py`.
 *
 * The desktop version exists because `pedalboard.Limiter` turned out to be a
 * *normalising* limiter: it pushed quiet material up to the threshold, adding
 * +4.2 dB to real tracks and up to +14 dB to a -26 dBFS tone. That re-masters
 * the audio instead of protecting it from clipping, so the project computes its
 * own. This port keeps the same rule: gain is reduced only where a sample would
 * exceed the threshold, and everything below it passes at exactly unity.
 */
object Limiter {

    // Gain is computed per block so the attack is sample-accurate while the
    // release stays smooth. 64 samples is 1.3 ms at 48 kHz.
    private const val BLOCK = 64

    /**
     * Limit [channels] to [thresholdDb] without changing quieter levels.
     *
     * One envelope is shared by all channels: attenuating them independently
     * would pull the stereo image towards the quieter side.
     */
    fun peakLimit(
        channels: Array<FloatArray>,
        sampleRate: Int,
        thresholdDb: Double = -0.5,
        releaseMs: Double = 80.0,
    ): Array<FloatArray> {
        require(sampleRate > 0) { "sample_rate must be positive" }
        require(thresholdDb.isFinite() && thresholdDb < 0) {
            "threshold_db must be negative and finite"
        }
        require(releaseMs > 0) { "release_ms must be positive" }
        if (channels.isEmpty()) return channels

        var length = channels.first().size
        for (channel in channels) length = min(length, channel.size)
        if (length == 0) return Array(channels.size) { FloatArray(0) }

        val threshold = Math.pow(10.0, thresholdDb / 20.0)
        val envelope = DoubleArray(length)
        for (index in 0 until length) {
            var peak = 0.0
            for (channel in channels) {
                val magnitude = abs(channel[index].toDouble())
                if (magnitude > peak) peak = magnitude
            }
            envelope[index] = peak
        }
        // What each sample needs to reach the threshold.
        val required = DoubleArray(length) { index ->
            min(1.0, threshold / max(envelope[index], 1e-12))
        }

        val blocks = (length + BLOCK - 1) / BLOCK
        val blockNeed = DoubleArray(blocks) { block ->
            var peak = 0.0
            val start = block * BLOCK
            val stop = min(start + BLOCK, length)
            for (index in start until stop) if (envelope[index] > peak) peak = envelope[index]
            min(1.0, threshold / max(peak, 1e-12))
        }

        val coefficient = exp(-BLOCK / (releaseMs * 1e-3 * sampleRate))
        val gains = DoubleArray(blocks)
        var gain = 1.0
        for (block in 0 until blocks) {
            val target = blockNeed[block]
            gain = if (target < gain) target                      // attack
            else target + (gain - target) * coefficient          // release
            gains[block] = gain
        }

        // Linear interpolation between block centres, matching numpy's interp.
        // The centres are computed once; recomputing them per sample made this
        // loop quadratic on a five-minute file.
        val centres = DoubleArray(blocks) { (it + 0.5) * BLOCK }
        val gainCurve = DoubleArray(length)
        var lower = 0
        for (sample in 0 until length) {
            val position = sample.toDouble()
            while (lower < blocks - 2 && centres[lower + 1] < position) lower++
            gainCurve[sample] = when {
                position <= centres[0] -> gains[0]
                position >= centres[blocks - 1] -> gains[blocks - 1]
                else -> {
                    val span = centres[lower + 1] - centres[lower]
                    if (span <= 0.0) gains[lower]
                    else gains[lower] + (gains[lower + 1] - gains[lower]) *
                        (position - centres[lower]) / span
                }
            }
        }

        return Array(channels.size) { channelIndex ->
            FloatArray(length) { index ->
                val applied = min(gainCurve[index], required[index])
                (channels[channelIndex][index] * applied).toFloat()
            }
        }
    }

    /** Shortest possible check: the peak after limiting never exceeds the threshold. */
    fun peakOf(channels: Array<FloatArray>): Double {
        var peak = 0.0
        for (channel in channels) for (value in channel) {
            val magnitude = abs(value.toDouble())
            if (magnitude > peak) peak = magnitude
        }
        return peak
    }
}
