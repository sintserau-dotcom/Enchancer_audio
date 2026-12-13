package com.enchancer.audio.dsp

import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.sin

/**
 * Deterministic signal generators, mirroring `android/reference/signals.py`.
 *
 * These exist so the port can be tested against the Python reference on the
 * *same numbers*. Nothing here uses a library primitive whose result differs
 * between Python and Kotlin: only `sin`, `exp`, powers of two and a linear
 * congruential generator, all of which IEEE-754 pins down closely enough that
 * a difference of more than a few ulps would signal a real defect.
 */
object Signals {

    const val SAMPLE_RATE = 48000

    /** x <- (1103515245 x + 12345) mod 2^31, matching the Python generator. */
    class Lcg(seed: Int) {
        private var state: Int = seed and 0x7FFFFFFF

        fun nextFloat(): Double {
            // 1103515245 * state overflows 32 bits, so the multiplication is
            // done in Long and masked back down, exactly as Python's big
            // integers behave under & 0x7FFFFFFF.
            state = ((1103515245L * state + 12345L) and 0x7FFFFFFFL).toInt()
            return state / 2147483648.0
        }

        /** The -1..1 variant the reference uses for noise. */
        fun nextBipolar(): Double = nextFloat() * 2.0 - 1.0
    }

    fun pureTone(
        frequency: Double = 440.0,
        seconds: Double = 2.0,
        amplitude: Double = 0.5,
        sampleRate: Int = SAMPLE_RATE,
    ): FloatArray {
        val count = (seconds * sampleRate).toInt()
        return FloatArray(count) { n ->
            (amplitude * sin(2.0 * Math.PI * frequency * n / sampleRate)).toFloat()
        }
    }

    /**
     * Clicks every [periodSeconds] over silence.
     *
     * A room measurement needs a sharp event followed by nothing but the room;
     * a steady tone has no attack, so there is no decay to measure. An earlier
     * version of the desktop tests used tones and measured nonsense.
     */
    fun impulseTrain(
        seconds: Double = 6.0,
        periodSeconds: Double = 0.5,
        sampleRate: Int = SAMPLE_RATE,
    ): FloatArray {
        val count = (seconds * sampleRate).toInt()
        val period = (periodSeconds * sampleRate).toInt()
        val out = FloatArray(count)
        var start = 0
        while (start < count) {
            out[start] = 0.9f
            start += period
        }
        return out
    }

    /**
     * Syllable-like material with real attacks, mirroring
     * `android/reference/signals.py::signal_speech_like`.
     *
     * A room measurement needs attacks. A steady tone has no decay to follow -
     * an earlier version of the desktop tests used tones and measured nonsense.
     * The envelope here is a train of 180 ms syllables with 40 ms decays, which
     * is roughly the rhythm of speech.
     */
    fun speechLike(
        seconds: Double = 12.0,
        seed: Int = 3,
        sampleRate: Int = SAMPLE_RATE,
    ): FloatArray {
        val count = (seconds * sampleRate).toInt()
        val syllable = (0.18 * sampleRate).toInt()
        val envelope = DoubleArray(count)
        val decayPerSample = 1.0 / (0.04 * sampleRate)
        var start = 0.0
        while (start < seconds) {
            val begin = (start * sampleRate).toInt()
            val stop = minOf(begin + syllable, count)
            for (offset in 0 until maxOf(0, stop - begin)) {
                val shape = Math.exp(-offset * decayPerSample)
                if (shape > envelope[begin + offset]) envelope[begin + offset] = shape
            }
            start += 0.25
        }

        val rnd = Lcg(seed)
        return FloatArray(count) { index ->
            val time = index.toDouble() / sampleRate
            val f0 = 120.0 + 20.0 * sin(2.0 * Math.PI * 0.7 * time)
            var voice = 0.0
            for (harmonic in 1..5) {
                voice += 0.5 / harmonic *
                    sin(2.0 * Math.PI * f0 * harmonic * time)
            }
            (voice * envelope[index] + 0.002 * rnd.nextBipolar()).toFloat()
        }
    }

    /** Exponentially decaying noise: the standard synthetic room impulse. */
    fun roomImpulseResponse(
        rt60: Double = 0.5,
        seed: Int = 7,
        sampleRate: Int = SAMPLE_RATE,
    ): FloatArray {
        val rnd = Lcg(seed)
        val length = (sampleRate * maxOf(rt60, 0.05) * 1.6).toInt()
        val out = FloatArray(length)
        val reference = maxOf(rt60, 0.05)
        for (index in 0 until length) {
            val seconds = index.toDouble() / sampleRate
            val envelope = Math.pow(10.0, -3.0 * seconds / reference)
            out[index] = (rnd.nextBipolar() * envelope).toFloat()
        }
        out[0] += 1.0f
        var peak = 0.0f
        for (value in out) {
            if (kotlin.math.abs(value) > peak) peak = kotlin.math.abs(value)
        }
        if (peak > 0f) {
            for (index in out.indices) out[index] /= peak
        }
        return out
    }

    /**
     * Full convolution in the order the reference uses.
     *
     * Deliberately not an FFT convolution: the port has to reproduce these
     * samples for the room measurement to be comparable, and a nested sum with
     * a fixed order gives both platforms the same result.
     */
    fun convolve(signal: FloatArray, impulse: FloatArray): FloatArray {
        val out = FloatArray(signal.size + impulse.size - 1)
        for (index in signal.indices) {
            val value = signal[index]
            if (value == 0f) continue
            for (tap in impulse.indices) {
                out[index + tap] += value * impulse[tap]
            }
        }
        return out
    }

    /** Truncate to [length] and normalise so the loudest sample is [peak]. */
    fun trimAndNormalise(samples: FloatArray, length: Int, peak: Float = 0.9f): FloatArray {
        val out = FloatArray(length)
        System.arraycopy(samples, 0, out, 0, minOf(length, samples.size))
        var maximum = 0.0f
        for (value in out) {
            val magnitude = kotlin.math.abs(value)
            if (magnitude > maximum) maximum = magnitude
        }
        if (maximum > 0f) {
            val scale = peak / maximum
            for (index in out.indices) out[index] *= scale
        }
        return out
    }

    /** Natural log, kept here so callers do not pick up a different overload. */
    fun log(value: Double): Double = ln(value)

    /** 10^(x/20), the amplitude form of a dB value. */
    fun dbToAmplitude(db: Double): Double = Math.pow(10.0, db / 20.0)

    /** 20 log10(x), guarded against log of zero. */
    fun amplitudeToDb(amplitude: Double): Double =
        20.0 * ln(maxOf(amplitude, 1e-18)) / ln(10.0)

    fun hannWindow(size: Int): FloatArray = FloatArray(size) { index ->
        (0.5 - 0.5 * cos(2.0 * Math.PI * index / size)).toFloat()
    }

    fun rms(values: FloatArray, from: Int = 0, until: Int = values.size): Double {
        if (until <= from) return 0.0
        var sum = 0.0
        for (index in from until until) {
            val value = values[index].toDouble()
            sum += value * value
        }
        return kotlin.math.sqrt(sum / (until - from))
    }

    /** Unused by measurements, but referenced by the exponential helpers. */
    fun decayToZero(seconds: Double, rt60: Double): Double = exp(-6.907755 * seconds / rt60)
}
