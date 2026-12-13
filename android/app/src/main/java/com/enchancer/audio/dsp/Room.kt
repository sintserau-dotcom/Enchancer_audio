package com.enchancer.audio.dsp

import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Measure a room from the echoes already in a recording.
 *
 * Ported from `core/room.py`, and the port is verified against that file rather
 * than trusted: `RoomTest` rebuilds the same signals and compares the measured
 * reverberation time with the numbers in `reference.json`, which were produced
 * by the desktop implementation.
 *
 * The reasoning behind the algorithm lives in the Python module; this file
 * keeps the same names and the same constants so the two can be read side by
 * side. Where a decision looks arbitrary, the comment says which failure it
 * prevents.
 */
object Room {

    const val ROOM_DRY = 0
    const val ROOM_LIVE = 1
    const val ROOM_UNKNOWN = 2

    private const val FRAME = 1024
    private const val HOP = 256
    private const val MIN_RT60 = 0.12
    private const val MAX_TRUSTED_RT60 = 1.6
    private const val RT60_CALIBRATION_SCALE = 0.86
    private const val MIN_TARGET_RT60 = 0.08
    private const val BAND_TOLERANCE = 0.25

    /**
     * How many bands must agree before a measurement may be trusted.
     *
     * Two thirds: with seven octave bands, one or two failures are tolerated, a
     * half is not. At one half the density on a broken measurement read 0.52 and
     * passed, which is exactly the failure this feature exists to prevent.
     */
    private const val MIN_BAND_AGREEMENT = 2.0 / 3.0

    val BAND_EDGES_HZ = doubleArrayOf(0.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 16000.0)

    /**
     * What was measured, and whether it is allowed to drive a correction.
     *
     * A profile exists either way: a recording with no measurable tail still
     * gets an answer ("your room is dry"), which is useful on its own. Only
     * [usable] decides whether audio may be changed.
     */
    data class RoomProfile(
        val rt60ByBand: DoubleArray,
        val bandEdgesHz: DoubleArray,
        val rt60: Double,
        val tailRatioDb: Double,
        val echoDensity: Double,
        val sampleRate: Int,
        val verdict: Int,
        val confidence: Double,
        val reason: String,
        val measuredSeconds: Double,
    ) {
        val usable: Boolean
            get() = verdict == ROOM_LIVE && confidence >= 0.5

        fun describe(): String = when (verdict) {
            ROOM_DRY -> "Комната: послезвучие ${(rt60 * 1000).toInt()} мс — " +
                "слышимого хвоста нет"
            ROOM_LIVE -> "Комната: послезвучие ${(rt60 * 1000).toInt()} мс, " +
                "отражения ${"%.1f".format(tailRatioDb)} дБ, " +
                "уверенность ${(confidence * 100).toInt()}%"
            else -> "Комната: недостаточно данных ($reason)"
        }
    }

    /** Median of a slice, ignoring nothing: callers pass finite values only. */
    private fun median(values: DoubleArray): Double {
        if (values.isEmpty()) return Double.NaN
        val sorted = values.sortedArray()
        val middle = sorted.size / 2
        return if (sorted.size % 2 == 1) sorted[middle]
        else 0.5 * (sorted[middle - 1] + sorted[middle])
    }

    /** Linear-interpolated percentile, matching numpy's default method. */
    fun percentile(values: DoubleArray, fraction: Double): Double {
        if (values.isEmpty()) return Double.NaN
        if (values.size == 1) return values[0]
        val sorted = values.sortedArray()
        val position = fraction * (sorted.size - 1)
        val lower = kotlin.math.floor(position).toInt()
        val upper = kotlin.math.ceil(position).toInt()
        if (lower == upper) return sorted[lower]
        val weight = position - lower
        return sorted[lower] * (1.0 - weight) + sorted[upper] * weight
    }

    /**
     * Per-band energy envelope in dB, frames-first.
     *
     * The envelope is taken per octave rather than per bin: a room behaves
     * similarly across an octave, and narrow bands would turn measurement noise
     * into artefacts.
     */
    fun bandLevels(
        samples: FloatArray,
        sampleRate: Int,
        frame: Int = FRAME,
        hop: Int = HOP,
        edges: DoubleArray = BAND_EDGES_HZ,
    ): Array<DoubleArray> {
        val bands = edges.size - 1
        if (samples.size < frame) {
            return Array(bands) { DoubleArray(0) }
        }
        val count = 1 + (samples.size - frame) / hop
        val out = Array(bands) { DoubleArray(count) }
        val window = Signals.hannWindow(frame)
        val binFrequency = DoubleArray(frame / 2 + 1) { bin ->
            bin.toDouble() * sampleRate / frame
        }
        // Which band each bin belongs to, so the mask is computed once rather
        // than per frame - it is the same for every frame.
        val bandOfBin = IntArray(frame / 2 + 1) { -1 }
        for (bin in bandOfBin.indices) {
            val frequency = binFrequency[bin]
            for (band in 0 until bands) {
                if (frequency >= edges[band] && frequency < edges[band + 1]) {
                    bandOfBin[bin] = band
                    break
                }
            }
        }
        val binCount = IntArray(bands)
        for (band in bandOfBin) if (band >= 0) binCount[band]++
        val power = DoubleArray(bands)
        val scratch = FloatArray(frame)
        for (index in 0 until count) {
            val offset = index * hop
            for (sample in 0 until frame) {
                scratch[sample] = samples[offset + sample] * window[sample]
            }
            val spectrum = Fft.powerSpectrum(scratch, frame)
            for (band in 0 until bands) power[band] = 0.0
            for (bin in spectrum.indices) {
                val band = bandOfBin[bin]
                if (band >= 0) power[band] += spectrum[bin]
            }
            for (band in 0 until bands) {
                out[band][index] = if (binCount[band] == 0) -200.0
                else 10.0 * log10(power[band] / binCount[band] + 1e-20)
            }
        }
        return out
    }

    /** Three-frame moving average, `mode="same"`, matching numpy's convolve. */
    private fun smooth3(values: DoubleArray): DoubleArray {
        val out = DoubleArray(values.size)
        for (index in values.indices) {
            var sum = 0.0
            var count = 0
            for (offset in -1..1) {
                val at = index + offset
                if (at in values.indices) {
                    sum += values[at]
                    count++
                }
            }
            out[index] = sum / count
        }
        return out
    }

    /**
     * Frames where a band jumps: candidates for a direct sound.
     *
     * The baseline is the median of a window ending a few frames *before* the
     * frame under test. Comparing against the maximum of recent frames misses
     * the gradual rise of a real attack, which is what the first version did.
     */
    fun onsetsFromLevels(
        levelsDb: DoubleArray,
        frameRate: Double,
        minRiseDb: Double = 10.0,
        lookBack: Int = 8,
    ): IntArray {
        if (levelsDb.size < lookBack * 4) return IntArray(0)
        val smooth = smooth3(levelsDb)
        val picked = ArrayList<Int>()
        var last = -lookBack * 3
        var index = lookBack * 2
        val stop = smooth.size - 40
        while (index < stop) {
            val before = DoubleArray(lookBack * 2 - 2) { smooth[index - lookBack * 2 + it] }
            var allFinite = true
            for (value in before) if (!value.isFinite()) allFinite = false
            if (allFinite && before.size >= 2) {
                if (smooth[index] - percentile(before, 0.5) >= minRiseDb) {
                    if (index - last >= lookBack * 2) {
                        picked.add(index)
                        last = index
                    }
                }
            }
            index++
        }
        return picked.toIntArray()
    }

    /**
     * Reverberation time from the fall that follows one sharp attack.
     *
     * Only the part that is actually falling is fitted. Fitting a fixed window
     * after every loud frame invented a 0.48 s room on a dry file and produced
     * "rooms" of 70-116 s when the next syllable flattened the slope.
     */
    fun decayAfterOnset(
        levelsDb: DoubleArray,
        frameRate: Double,
        onset: Int,
        spanFrames: Int = 60,
    ): Double {
        val end = min(onset + spanFrames, levelsDb.size)
        if (end - onset < 12) return Double.NaN
        val segment = DoubleArray(end - onset) { levelsDb[onset + it] }
        for (value in segment) if (!value.isFinite()) return Double.NaN

        var floor = Double.MAX_VALUE
        for (value in segment) if (value < floor) floor = value
        var stop = -1
        for (offset in segment.indices) {
            if (segment[offset] <= floor + 3.0) {
                stop = offset
                break
            }
        }
        if (stop < 0) return Double.NaN
        if (stop < 6) return 0.02 // falls to the floor almost at once: dry
        if (segment[0] - segment[stop - 1] < 12.0) return Double.NaN

        // Least-squares slope of level against time.
        var sumX = 0.0
        var sumY = 0.0
        var sumXX = 0.0
        var sumXY = 0.0
        for (index in 0 until stop) {
            val x = index / frameRate
            val y = segment[index]
            sumX += x
            sumY += y
            sumXX += x * x
            sumXY += x * y
        }
        val denominator = stop * sumXX - sumX * sumX
        if (abs(denominator) < 1e-18) return Double.NaN
        val slope = (stop * sumXY - sumX * sumY) / denominator
        if (slope >= -0.5) return Double.NaN
        var value = 60.0 / -slope
        // The first frames after an attack still carry the direct sound, which
        // makes the measured fall steeper than the true decay. Calibrated
        // against known impulse responses.
        value *= RT60_CALIBRATION_SCALE
        return max(value, 0.02)
    }

    /**
     * Estimate the room from the echoes in [mono].
     *
     * Only the first [maxSeconds] are examined: a room is a constant, so a few
     * seconds of material describe it.
     */
    fun measureRoom(
        mono: FloatArray,
        sampleRate: Int,
        maxSeconds: Double? = 30.0,
    ): RoomProfile {
        require(sampleRate > 0) { "sample_rate must be positive" }
        require(mono.size >= FRAME * 8) { "audio is too short to measure a room" }
        for (value in mono) require(value.isFinite()) { "audio contains NaN or infinite samples" }

        var used = mono
        if (maxSeconds != null && maxSeconds > 0) {
            val limit = (sampleRate * maxSeconds).toInt()
            if (mono.size > limit) used = mono.copyOf(limit)
        }

        val edges = BAND_EDGES_HZ
        val bands = edges.size - 1
        val levels = bandLevels(used, sampleRate, FRAME, HOP, edges)
        val frameRate = sampleRate.toDouble() / HOP

        val rt60 = DoubleArray(bands) { Double.NaN }
        for (band in 0 until bands) {
            val envelope = levels[band]
            var anyFinite = false
            for (value in envelope) if (value.isFinite()) anyFinite = true
            if (!anyFinite) continue
            val onsets = onsetsFromLevels(envelope, frameRate)
            val estimates = ArrayList<Double>()
            for (onset in onsets.take(40)) {
                val value = decayAfterOnset(envelope, frameRate, onset)
                if (value.isFinite() && value <= MAX_TRUSTED_RT60) estimates.add(value)
            }
            if (estimates.isNotEmpty()) rt60[band] = median(estimates.toDoubleArray())
        }

        val measured = rt60.filter { it.isFinite() }.toDoubleArray()
        val tailRatios = ArrayList<Double>()
        for (band in 0 until bands) {
            val finite = levels[band].filter { it.isFinite() }.toDoubleArray()
            if (finite.isNotEmpty()) {
                tailRatios.add(percentile(finite, 0.10) - percentile(finite, 0.95))
            }
        }
        val typicalTail = if (tailRatios.isEmpty()) 0.0
        else median(tailRatios.toDoubleArray())

        if (measured.isEmpty()) {
            return RoomProfile(
                rt60ByBand = DoubleArray(bands) { Double.NaN },
                bandEdgesHz = edges,
                rt60 = 0.0,
                tailRatioDb = typicalTail,
                echoDensity = 0.0,
                sampleRate = sampleRate,
                verdict = ROOM_UNKNOWN,
                confidence = 0.0,
                reason = "в записи нет чётких атак, по которым видно послезвучие",
                measuredSeconds = used.size.toDouble() / sampleRate,
            )
        }

        val typicalRt60 = median(measured)
        // Agreement between bands is the evidence: a room decays similarly in
        // neighbouring octaves, so bands that agree mean a room was measured
        // rather than an artefact of the material.
        //
        // The share of bands within a quarter of the median is measured, not the
        // standard deviation. The first version used the deviation and was wrong
        // in two ways at once: it deviated around the mean while claiming the
        // median, and it accepted a measurement where half the bands had
        // collapsed to the 0.02 s floor.
        var inside = 0
        for (value in measured) {
            if (abs(value - typicalRt60) / max(typicalRt60, 1e-6) <= BAND_TOLERANCE) inside++
        }
        val density = (inside.toDouble() / measured.size).coerceIn(0.0, 1.0)

        val verdict: Int
        val confidence: Double
        val reason: String
        if (typicalRt60 < MIN_RT60) {
            verdict = ROOM_DRY
            confidence = (1.0 - typicalRt60 / MIN_RT60).coerceIn(0.0, 1.0)
            reason = "послезвучие ${(typicalRt60 * 1000).toInt()} мс — слышимого хвоста нет"
        } else if (measured.size < 3) {
            verdict = ROOM_UNKNOWN
            confidence = 0.0
            reason = "спад измерен только в части полос"
        } else if (density < MIN_BAND_AGREEMENT) {
            verdict = ROOM_UNKNOWN
            confidence = density
            reason = "полосы не согласны — скорее всего измерен не хвост, а материал"
        } else {
            verdict = ROOM_LIVE
            confidence = density
            reason = ""
        }

        return RoomProfile(
            rt60ByBand = rt60,
            bandEdgesHz = edges,
            rt60 = typicalRt60,
            tailRatioDb = typicalTail,
            echoDensity = density,
            sampleRate = sampleRate,
            verdict = verdict,
            confidence = confidence,
            reason = reason,
            measuredSeconds = used.size.toDouble() / sampleRate,
        )
    }

    /**
     * Gain curve that shortens a band's decay from [rt60] to [targetRt60].
     *
     * A shorter tail means a *faster* fall, so the extra loss to supply is
     * `targetRate - measuredRate`, not the other way round: getting the sign
     * backwards made the correction a no-op on the desktop.
     */
    fun shortenBandTail(
        levelsDb: DoubleArray,
        frameRate: Double,
        rt60: Double,
        targetRt60: Double,
    ): DoubleArray {
        val measuredRate = 60.0 / max(rt60, 1e-6)
        val targetRate = 60.0 / max(targetRt60, 1e-6)
        val extra = max(0.0, targetRate - measuredRate) / frameRate
        if (extra <= 0.0) return DoubleArray(levelsDb.size)

        val fall = DoubleArray(levelsDb.size)
        for (index in 1 until levelsDb.size) {
            fall[index] = max(0.0, levelsDb[index - 1] - levelsDb[index])
        }

        val gain = DoubleArray(levelsDb.size)
        val natural = 60.0 / max(rt60, 1e-6) / frameRate
        val tailFrames = max(1.0, 60.0 / max(natural, 1e-9))
        val ratio = extra / max(natural, 1e-9)
        val riseThreshold = max(4.0, 0.5 * natural)
        var accumulated = 0.0
        for (index in 1 until levelsDb.size) {
            val rise = levelsDb[index] - levelsDb[index - 1]
            // A new attack owns this frame: the correction starts again, so it
            // never piles up into a permanent dip on the whole file.
            if (rise > riseThreshold) accumulated = 0.0
            accumulated += (fall[index] / (natural * tailFrames)) * 18.0 * ratio * 2.0
            accumulated = min(accumulated, 18.0)
            gain[index] = -accumulated
        }
        return gain
    }

    /**
     * Shorten the measured tail, leaving the direct sound alone.
     *
     * Mirrors `core/room.py::reduce_reverb` step for step, including the order
     * in which the gains are computed and applied, so the port can be compared
     * with the desktop on identical input.
     *
     * The processing is a per-band envelope gain: all bands are filtered out of
     * the same frames, each is scaled by its own gain curve, and the result is
     * overlap-added with the squared Hann window as the weight. Adding all
     * bands back means the sum is the original signal with only the decays
     * altered - no band is dropped, no band is added twice.
     */
    fun reduceReverb(
        channels: Array<FloatArray>,
        sampleRate: Int,
        profile: RoomProfile,
        strength: Double = 0.6,
        maxSeconds: Double? = 30.0,
    ): Array<FloatArray> {
        require(sampleRate > 0) { "sample_rate must be positive" }
        require(strength in 0.0..1.0) { "strength must be between 0 and 1" }

        var limit = channels.firstOrNull()?.size ?: 0
        for (channel in channels) limit = min(limit, channel.size)
        require(limit >= FRAME * 8) { "audio is too short to process reverb" }

        if (strength == 0.0 || !profile.usable) {
            return Array(channels.size) { channel -> channels[channel].copyOf() }
        }

        if (maxSeconds != null && maxSeconds > 0) {
            val allowed = (sampleRate * maxSeconds).toInt()
            if (limit > allowed) limit = allowed
        }

        val edges = profile.bandEdgesHz
        val bands = edges.size - 1
        val target = max(MIN_TARGET_RT60, profile.rt60 * (1.0 - 0.55 * strength))
        val frameRate = sampleRate.toDouble() / HOP
        val count = 1 + (limit - FRAME) / HOP
        val window = Signals.hannWindow(FRAME)
        val binFrequency = DoubleArray(FRAME / 2 + 1) { bin ->
            bin.toDouble() * sampleRate / FRAME
        }

        return Array(channels.size) { channel ->
            val source = channels[channel]
            val gains = Array(bands) { DoubleArray(count) }
            for (band in 0 until bands) {
                val rt60 = profile.rt60ByBand[band]
                if (!rt60.isFinite() || rt60 <= MIN_RT60) continue
                // Recompute this band's envelope from the same frames the Python
                // code uses: mean power over the band's bins, in dB.
                val levels = DoubleArray(count)
                val scratch = FloatArray(FRAME)
                for (index in 0 until count) {
                    val offset = index * HOP
                    for (sample in 0 until FRAME) {
                        scratch[sample] = source[offset + sample] * window[sample]
                    }
                    val spectrum = Fft.powerSpectrum(scratch, FRAME)
                    var sum = 0.0
                    var bins = 0
                    for (bin in spectrum.indices) {
                        if (binFrequency[bin] >= edges[band] && binFrequency[bin] < edges[band + 1]) {
                            sum += spectrum[bin]
                            bins++
                        }
                    }
                    levels[index] = if (bins == 0) -200.0
                    else 10.0 * log10(sum / bins + 1e-20)
                }
                gains[band] = shortenBandTail(levels, frameRate, rt60, target)
            }

            val accumulator = DoubleArray(limit + FRAME)
            val weight = DoubleArray(limit + FRAME)
            val real = DoubleArray(FRAME)
            val imaginary = DoubleArray(FRAME)
            val inBand = Array(bands) { band ->
                BooleanArray(FRAME / 2 + 1) { bin ->
                    binFrequency[bin] >= edges[band] && binFrequency[bin] < edges[band + 1]
                }
            }

            for (index in 0 until count) {
                val offset = index * HOP
                for (sample in 0 until FRAME) {
                    real[sample] = (source[offset + sample] * window[sample]).toDouble()
                    imaginary[sample] = 0.0
                }
                Fft.transform(real, imaginary)
                for (band in 0 until bands) {
                    val amplitude = Signals.dbToAmplitude(gains[band][index])
                    val mask = inBand[band]
                    for (bin in mask.indices) {
                        if (mask[bin]) {
                            real[bin] *= amplitude
                            imaginary[bin] *= amplitude
                        }
                    }
                }
                // The transform packed the spectrum into complex bins, so the
                // negative frequencies were scaled along with the positive ones
                // by symmetry. Rebuild them explicitly to guarantee a real
                // output regardless of floating-point drift.
                for (bin in 1 until FRAME / 2) {
                    real[FRAME - bin] = real[bin]
                    imaginary[FRAME - bin] = -imaginary[bin]
                }
                inverseTransform(real, imaginary)
                for (sample in 0 until FRAME) {
                    accumulator[offset + sample] += real[sample] * window[sample]
                    weight[offset + sample] += window[sample].toDouble() * window[sample]
                }
            }

            FloatArray(limit) { index ->
                if (weight[index] > 1e-9) (accumulator[index] / weight[index]).toFloat()
                else source[index]
            }
        }
    }

    /** Inverse of [Fft.transform] via conjugation and 1/N scaling. */
    private fun inverseTransform(real: DoubleArray, imaginary: DoubleArray) {
        val size = real.size
        for (index in imaginary.indices) imaginary[index] = -imaginary[index]
        Fft.transform(real, imaginary)
        val scale = 1.0 / size
        for (index in 0 until size) {
            real[index] *= scale
            imaginary[index] = -imaginary[index] * scale
        }
    }

    /** Median helper exposed for the UI summary. */
    fun medianOf(values: DoubleArray): Double = median(values)

    /** Natural log, for callers that want a dB conversion here. */
    fun toDb(amplitude: Double): Double = 20.0 * ln(max(amplitude, 1e-18)) / ln(10.0)
}
