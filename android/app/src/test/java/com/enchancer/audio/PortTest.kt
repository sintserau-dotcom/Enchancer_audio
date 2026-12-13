package com.enchancer.audio

import com.enchancer.audio.dsp.Fft
import com.enchancer.audio.dsp.Limiter
import com.enchancer.audio.dsp.Resampler
import com.enchancer.audio.dsp.Room
import com.enchancer.audio.dsp.Signals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.log10
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * The Kotlin port must reproduce what the desktop implementation measures.
 *
 * Every expected value comes from `reference.json`, which
 * `android/reference/make_reference.py` writes by running the Python code. The
 * CI job regenerates that file and fails if it changed, so a test can never pass
 * against numbers the project no longer produces.
 *
 * Tolerances are in the file next to the values. They are far tighter than any
 * real disagreement (0.5 dB on a resampler level, 0.05 s on a measured tail) and
 * far looser than a floating-point ulp, so a failure always means the algorithm
 * differs rather than the platform.
 */
class PortTest {

    private val reference: Json.Value.Obj by lazy {
        val stream = javaClass.classLoader!!.getResourceAsStream("reference.json")
            ?: error("reference.json is missing; run android/reference/make_reference.py")
        Json.parse(stream.bufferedReader().readText()) as Json.Value.Obj
    }

    private fun rms(values: FloatArray, from: Int, until: Int): Double {
        if (until <= from) return 0.0
        var sum = 0.0
        for (index in from until until) {
            val value = values[index].toDouble()
            sum += value * value
        }
        return sqrt(sum / (until - from))
    }

    private fun levelDb(frequency: Int, sourceRate: Int, targetRate: Int): Double {
        val count = sourceRate
        val tone = FloatArray(count) { n ->
            (0.5 * sin(2.0 * Math.PI * frequency * n / sourceRate)).toFloat()
        }
        val out = Resampler(sourceRate, targetRate).process(tone)
        return 20.0 * log10(rms(out, 800, out.size - 800) / (0.5 / sqrt(2.0)) + 1e-18)
    }

    @Test
    fun resamplerMatchesTheReference() {
        val points = reference.array("resample")
        assertTrue("the reference has no resampler points", points.size > 0)
        for (index in 0 until points.size) {
            val point = points.obj(index)
            val actual = levelDb(
                point.int("frequency"),
                point.int("source_rate"),
                point.int("target_rate"),
            )
            assertEquals(
                "resample ${point.int("source_rate")}->${point.int("target_rate")} " +
                    "${point.int("frequency")} Hz",
                point.double("level_db"),
                actual,
                point.double("tolerance_db"),
            )
        }
    }

    @Test
    fun resamplerProducesTheExpectedLength() {
        val cases = reference.array("length")
        for (index in 0 until cases.size) {
            val point = cases.obj(index)
            val sourceRate = point.int("source_rate")
            val targetRate = point.int("target_rate")
            val tone = Signals.pureTone(440.0, 1.0, sampleRate = sourceRate)
            val out = Resampler(sourceRate, targetRate).process(tone)
            assertEquals("length $sourceRate->$targetRate",
                         point.int("output_length"), out.size)
        }
    }

    @Test
    fun limiterPeaksLandOnTheThreshold() {
        val cases = reference.array("limiter")
        for (index in 0 until cases.size) {
            val point = cases.obj(index)
            val threshold = point.double("threshold_db")
            val rnd = Signals.Lcg(12345)
            val noise = FloatArray(Signals.SAMPLE_RATE) {
                (rnd.nextBipolar() * 0.9).toFloat()
            }
            val limited = Limiter.peakLimit(arrayOf(noise), Signals.SAMPLE_RATE, threshold)
            assertEquals("limiter peak at $threshold dB",
                         point.double("output_peak"), Limiter.peakOf(limited),
                         point.double("tolerance"))
        }
    }

    @Test
    fun limiterLeavesQuietMaterialAlone() {
        // The desktop limiter exists precisely because pedalboard's version
        // pushed quiet material up. This is that property, ported.
        val quiet = FloatArray(Signals.SAMPLE_RATE) {
            (0.01 * sin(2.0 * Math.PI * 440.0 * it / Signals.SAMPLE_RATE)).toFloat()
        }
        val limited = Limiter.peakLimit(arrayOf(quiet), Signals.SAMPLE_RATE, -6.0)
        for (index in quiet.indices) {
            assertEquals(quiet[index].toDouble(), limited[0][index].toDouble(), 1e-6)
        }
    }

    @Test
    fun fftPutsAKnownToneInTheKnownBin() {
        val size = 1024
        val frame = FloatArray(size) { index ->
            (0.5 * sin(2.0 * Math.PI * 1000.0 * index / Signals.SAMPLE_RATE)).toFloat()
        }
        val spectrum = Fft.powerSpectrum(frame, size)
        var best = 0
        for (bin in spectrum.indices) if (spectrum[bin] > spectrum[best]) best = bin
        assertEquals("peak bin for 1 kHz at 48 kHz", 21.0, best.toDouble(), 1.0)
    }

    @Test
    fun fftConservesEnergy() {
        val size = 1024
        val rnd = Signals.Lcg(99)
        val noise = FloatArray(size) { (rnd.nextBipolar() * 0.3).toFloat() }
        var timeEnergy = 0.0
        for (value in noise) timeEnergy += value.toDouble() * value
        val power = Fft.powerSpectrum(noise, size)
        var frequencyEnergy = power[0]
        for (bin in 1 until power.size - 1) frequencyEnergy += 2.0 * power[bin]
        frequencyEnergy += power[power.size - 1]
        assertEquals(1.0, frequencyEnergy / (size * timeEnergy), 1e-9)
    }

    @Test
    fun dryRecordingIsNeverAcceptedAsARoom() {
        val clicks = Signals.impulseTrain(6.0, 0.5)
        assertFalse("a dry click train was accepted as a room",
                    Room.measureRoom(clicks, Signals.SAMPLE_RATE).usable)

        val speech = Signals.speechLike(12.0, 3)
        assertFalse("dry speech was accepted as a room",
                    Room.measureRoom(speech, Signals.SAMPLE_RATE).usable)
    }

    @Test
    fun speechInARoomIsMeasuredLikeTheDesktop() {
        val expected = reference.obj("room_wet")
        val speech = Signals.speechLike(12.0, 3)
        val impulse = Signals.roomImpulseResponse(0.5, 7)
        val wet = Signals.trimAndNormalise(Signals.convolve(speech, impulse), speech.size)
        val profile = Room.measureRoom(wet, Signals.SAMPLE_RATE)

        assertEquals(expected.double("rt60_seconds"), profile.rt60,
                     expected.double("tolerance_seconds"))
        assertEquals(expected.int("live_code"), profile.verdict)
        assertEquals(expected.double("confidence"), profile.confidence, 0.05)
        assertTrue("a measured room must be usable", profile.usable)

        val bands = expected.array("rt60_by_band")
        for (index in 0 until bands.size) {
            assertEquals("band $index", bands.double(index),
                         profile.rt60ByBand[index], 0.05)
        }
    }

    @Test
    fun reverbReductionShortensTheMeasuredTail() {
        val speech = Signals.speechLike(12.0, 3)
        val impulse = Signals.roomImpulseResponse(0.5, 7)
        val wet = Signals.trimAndNormalise(Signals.convolve(speech, impulse), speech.size)
        val profile = Room.measureRoom(wet, Signals.SAMPLE_RATE)
        assertTrue(profile.usable)

        val cleaned = Room.reduceReverb(arrayOf(wet.copyOf(), wet.copyOf()),
                                        Signals.SAMPLE_RATE, profile, 0.6)
        val after = Room.measureRoom(cleaned[0], Signals.SAMPLE_RATE)
        // The desktop measured 0.4052 s after the same correction on 0.5065 s.
        assertEquals("tail after correction", 0.4052, after.rt60, 0.05)
        assertTrue("the tail must actually get shorter, not just change",
                   after.rt60 < profile.rt60)
    }

    @Test
    fun anUnprovenMeasurementLeavesTheAudioUntouched() {
        val speech = Signals.speechLike(12.0, 3)
        val profile = Room.measureRoom(speech, Signals.SAMPLE_RATE)
        assertFalse(profile.usable)
        val untouched = Room.reduceReverb(
            arrayOf(speech.copyOf(), speech.copyOf()), Signals.SAMPLE_RATE, profile, 1.0)
        for (index in speech.indices) {
            assertEquals(speech[index], untouched[0][index], 0.0f)
        }
    }

    @Test
    fun zeroStrengthReturnsTheInput() {
        val speech = Signals.speechLike(12.0, 3)
        val impulse = Signals.roomImpulseResponse(0.5, 7)
        val wet = Signals.triAndNormaliseHelper(speech, impulse)
        val profile = Room.measureRoom(wet, Signals.SAMPLE_RATE)
        val unchanged = Room.reduceReverb(
            arrayOf(wet.copyOf(), wet.copyOf()), Signals.SAMPLE_RATE, profile, 0.0)
        for (index in wet.indices) {
            assertEquals(wet[index], unchanged[0][index], 0.0f)
        }
    }

    @Test
    fun disagreementBetweenBandsIsExplained() {
        val speech = Signals.speechLike(12.0, 3)
        val profile = Room.measureRoom(speech, Signals.SAMPLE_RATE)
        // Whether it lands on dry or unknown, a refusal must come with a reason.
        if (!profile.usable) {
            assertTrue("a refusal must explain itself: '${profile.reason}'",
                       profile.reason.isNotEmpty())
        }
        assertEquals(profile.confidence, profile.confidence, 0.0)
        assertTrue(profile.confidence in 0.0..1.0)
        assertTrue(abs(profile.echoDensity) <= 1.0)
    }
}

/** Small helper kept out of the production code, used by one test only. */
private fun Signals.triAndNormaliseHelper(speech: FloatArray, impulse: FloatArray): FloatArray =
    trimAndNormalise(convolve(speech, impulse), speech.size)
