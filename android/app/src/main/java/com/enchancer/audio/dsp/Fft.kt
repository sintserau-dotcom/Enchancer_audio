package com.enchancer.audio.dsp

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * In-place iterative radix-2 FFT.
 *
 * Written by hand rather than pulled from a library for one reason: the port is
 * verified against the Python reference, so the transform has to be something
 * whose exact behaviour can be reasoned about and whose accuracy can be
 * measured here. The desktop uses numpy's FFT, which may differ in the last
 * bits; the tests compare with a tolerance far above that and far below any
 * algorithmic mistake.
 *
 * Only power-of-two sizes are supported, which is what the measurements use
 * (1024 and 2048). Sizes are cached: the bit-reversal permutation and the
 * twiddle factors are computed once per size rather than per call, because a
 * room measurement runs thousands of transforms.
 */
object Fft {

    private class Plan(val size: Int) {
        val reverse = IntArray(size)
        val cosTable = DoubleArray(size / 2)
        val sinTable = DoubleArray(size / 2)

        init {
            var bits = 0
            while ((1 shl bits) < size) bits++
            for (index in 0 until size) {
                var value = index
                var result = 0
                for (bit in 0 until bits) {
                    result = (result shl 1) or (value and 1)
                    value = value shr 1
                }
                reverse[index] = result
            }
            for (index in 0 until size / 2) {
                val angle = -2.0 * PI * index / size
                cosTable[index] = cos(angle)
                sinTable[index] = sin(angle)
            }
        }
    }

    private val plans = HashMap<Int, Plan>()

    private fun planFor(size: Int): Plan {
        if (size and (size - 1) != 0) {
            throw IllegalArgumentException("FFT size must be a power of two, got $size")
        }
        return plans.getOrPut(size) { Plan(size) }
    }

    /**
     * Transform [real] in place. Returns the packed spectrum as two arrays of
     * length `size / 2 + 1` (DC to Nyquist inclusive), which is what every
     * caller in this port actually uses.
     */
    fun transform(real: DoubleArray, imaginary: DoubleArray) {
        val size = real.size
        require(imaginary.size == size) { "real and imaginary must match" }
        val plan = planFor(size)

        for (index in 0 until size) {
            val target = plan.reverse[index]
            if (target > index) {
                var temporary = real[index]
                real[index] = real[target]
                real[target] = temporary
                temporary = imaginary[index]
                imaginary[index] = imaginary[target]
                imaginary[target] = temporary
            }
        }

        var width = 2
        while (width <= size) {
            val half = width / 2
            val step = size / width
            var start = 0
            while (start < size) {
                var offset = 0
                while (offset < half) {
                    val tableIndex = offset * step
                    val cosine = plan.cosTable[tableIndex]
                    val sine = plan.sinTable[tableIndex]
                    val left = start + offset
                    val right = left + half
                    val rightReal = real[right] * cosine - imaginary[right] * sine
                    val rightImaginary = real[right] * sine + imaginary[right] * cosine
                    real[right] = real[left] - rightReal
                    imaginary[right] = imaginary[left] - rightImaginary
                    real[left] += rightReal
                    imaginary[left] += rightImaginary
                    offset++
                }
                start += width
            }
            width *= 2
        }
    }

    /** Power spectrum of one real frame, length `size / 2 + 1`. */
    fun powerSpectrum(frame: FloatArray, size: Int = frame.size): DoubleArray {
        val real = DoubleArray(size)
        val imaginary = DoubleArray(size)
        val copy = minOf(size, frame.size)
        for (index in 0 until copy) real[index] = frame[index].toDouble()
        transform(real, imaginary)
        val bins = size / 2 + 1
        return DoubleArray(bins) { bin ->
            real[bin] * real[bin] + imaginary[bin] * imaginary[bin]
        }
    }

    /** Magnitude spectrum, the form the confidence map works with. */
    fun magnitudeSpectrum(frame: FloatArray, size: Int = frame.size): DoubleArray {
        val real = DoubleArray(size)
        val imaginary = DoubleArray(size)
        val copy = minOf(size, frame.size)
        for (index in 0 until copy) real[index] = frame[index].toDouble()
        transform(real, imaginary)
        val bins = size / 2 + 1
        return DoubleArray(bins) { bin ->
            sqrt(real[bin] * real[bin] + imaginary[bin] * imaginary[bin])
        }
    }
}
