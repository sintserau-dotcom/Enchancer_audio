package com.enchancer.audio.io

import java.io.File
import java.io.RandomAccessFile

/**
 * Read and write WAV files without a third-party library.
 *
 * The desktop app uses `soundfile` (libsndfile), which is not available on
 * Android without shipping a native build. The formats that actually matter for
 * this feature are narrow - PCM 16/24/32-bit and IEEE float, mono or stereo -
 * so parsing the RIFF header by hand is a few dozen lines and removes a
 * dependency, a licence question and several megabytes from the APK.
 *
 * Unsupported formats fail with a message that says what was found, rather than
 * producing noise: an 8-bit or MP3 file is not something to guess at.
 */
object WavIo {

    class Audio(val channels: Array<FloatArray>, val sampleRate: Int) {
        val channelCount: Int get() = channels.size
        val length: Int get() = channels.firstOrNull()?.size ?: 0
        fun durationSeconds(): Double = length.toDouble() / sampleRate
    }

    class UnsupportedFormat(message: String) : Exception(message)

    fun read(file: File): Audio = read(file.readBytes())

    fun read(bytes: ByteArray): Audio {
        if (bytes.size < 44) throw UnsupportedFormat("the file is too short to be a WAV")
        if (tag(bytes, 0) != "RIFF" || tag(bytes, 8) != "WAVE") {
            throw UnsupportedFormat("not a RIFF/WAVE file (found ${tag(bytes, 0)})")
        }

        var offset = 12
        var format = 0
        var channelCount = 0
        var sampleRate = 0
        var bitsPerSample = 0
        var dataOffset = -1
        var dataSize = 0

        while (offset + 8 <= bytes.size) {
            val id = tag(bytes, offset)
            val size = readIntLE(bytes, offset + 4)
            val body = offset + 8
            if (size < 0 || body + size > bytes.size) {
                // A truncated file is common when sharing was interrupted;
                // reading what is there beats refusing the whole file.
                if (id == "data") {
                    dataOffset = body
                    dataSize = bytes.size - body
                    break
                }
                throw UnsupportedFormat("chunk '$id' claims $size bytes but the file ends")
            }
            when (id) {
                "fmt " -> {
                    format = readShortLE(bytes, body)
                    channelCount = readShortLE(bytes, body + 2)
                    sampleRate = readIntLE(bytes, body + 4)
                    bitsPerSample = readShortLE(bytes, body + 14)
                    if (format == 0xFFFE && size >= 40) {
                        // WAVE_FORMAT_EXTENSIBLE: the real format is in the
                        // first two bytes of the sub-format GUID.
                        format = readShortLE(bytes, body + 24)
                    }
                }
                "data" -> {
                    dataOffset = body
                    dataSize = size
                }
            }
            // Chunks are word-aligned: an odd size is followed by a pad byte.
            offset = body + size + (size and 1)
            if (dataOffset >= 0 && format != 0) break
        }

        if (format == 0 || channelCount <= 0 || sampleRate <= 0) {
            throw UnsupportedFormat("the fmt chunk is missing or incomplete")
        }
        if (dataOffset < 0) throw UnsupportedFormat("the data chunk is missing")

        val frameBytes = channelCount * (bitsPerSample / 8)
        if (frameBytes <= 0) throw UnsupportedFormat("invalid frame size")
        val frames = dataSize / frameBytes
        val channels = Array(channelCount) { FloatArray(frames) }

        when {
            format == 1 && bitsPerSample == 16 -> {
                for (frame in 0 until frames) {
                    val base = dataOffset + frame * frameBytes
                    for (channel in 0 until channelCount) {
                        val value = readShortLE(bytes, base + channel * 2)
                        channels[channel][frame] = value / 32768.0f
                    }
                }
            }
            format == 1 && bitsPerSample == 24 -> {
                for (frame in 0 until frames) {
                    val base = dataOffset + frame * frameBytes
                    for (channel in 0 until channelCount) {
                        val at = base + channel * 3
                        var value = (bytes[at].toInt() and 0xFF) or
                            ((bytes[at + 1].toInt() and 0xFF) shl 8) or
                            (bytes[at + 2].toInt() shl 16)
                        // Sign-extend bit 23.
                        if (value and 0x800000 != 0) value = value or 0xFF000000.toInt()
                        channels[channel][frame] = value / 8388608.0f
                    }
                }
            }
            format == 1 && bitsPerSample == 32 -> {
                for (frame in 0 until frames) {
                    val base = dataOffset + frame * frameBytes
                    for (channel in 0 until channelCount) {
                        channels[channel][frame] =
                            readIntLE(bytes, base + channel * 4) / 2147483648.0f
                    }
                }
            }
            format == 3 && bitsPerSample == 32 -> {
                for (frame in 0 until frames) {
                    val base = dataOffset + frame * frameBytes
                    for (channel in 0 until channelCount) {
                        channels[channel][frame] =
                            Float.fromBits(readIntLE(bytes, base + channel * 4))
                    }
                }
            }
            else -> throw UnsupportedFormat(
                "unsupported WAV: format $format, $bitsPerSample bits")
        }

        return Audio(channels, sampleRate)
    }

    /**
     * Write 24-bit PCM, the format the desktop saves by default.
     *
     * 24 bits rather than 16 because the correction changes the tail by a few
     * dB; at 16 bits the quantisation noise would sit at -96 dBFS and the
     * quieter tail would carry it. 32-bit float was rejected as needless: it
     * doubles the file for audio that never exceeds full scale.
     */
    fun write24(file: File, channels: Array<FloatArray>, sampleRate: Int) {
        val channelCount = channels.size
        val frames = channels.firstOrNull()?.size ?: 0
        val bytesPerSample = 3
        val dataSize = frames * channelCount * bytesPerSample
        val buffer = ByteArray(44 + dataSize)

        fun putTag(at: Int, value: String) {
            for (index in value.indices) buffer[at + index] = value[index].code.toByte()
        }
        fun putInt(at: Int, value: Int) {
            buffer[at] = (value and 0xFF).toByte()
            buffer[at + 1] = ((value shr 8) and 0xFF).toByte()
            buffer[at + 2] = ((value shr 16) and 0xFF).toByte()
            buffer[at + 3] = ((value shr 24) and 0xFF).toByte()
        }
        fun putShort(at: Int, value: Int) {
            buffer[at] = (value and 0xFF).toByte()
            buffer[at + 1] = ((value shr 8) and 0xFF).toByte()
        }

        putTag(0, "RIFF")
        putInt(4, 36 + dataSize)
        putTag(8, "WAVE")
        putTag(12, "fmt ")
        putInt(16, 16)
        putShort(20, 1)                                  // PCM
        putShort(22, channelCount)
        putInt(24, sampleRate)
        putInt(28, sampleRate * channelCount * bytesPerSample)
        putShort(32, channelCount * bytesPerSample)
        putShort(34, bytesPerSample * 8)
        putTag(36, "data")
        putInt(40, dataSize)

        var at = 44
        for (frame in 0 until frames) {
            for (channel in 0 until channelCount) {
                val sample = channels[channel][frame]
                // Clamp before scaling: a value above 1.0 would wrap into a
                // loud click instead of clipping quietly.
                val scaled = (sample.coerceIn(-1.0f, 1.0f) * 8388607.0f).toInt()
                buffer[at] = (scaled and 0xFF).toByte()
                buffer[at + 1] = ((scaled shr 8) and 0xFF).toByte()
                buffer[at + 2] = ((scaled shr 16) and 0xFF).toByte()
                at += 3
            }
        }
        file.writeBytes(buffer)
    }

    private fun tag(bytes: ByteArray, at: Int): String =
        String(bytes, at, 4, Charsets.US_ASCII)

    private fun readShortLE(bytes: ByteArray, at: Int): Int =
        (bytes[at].toInt() and 0xFF) or ((bytes[at + 1].toInt() and 0xFF) shl 8)

    private fun readIntLE(bytes: ByteArray, at: Int): Int =
        (bytes[at].toInt() and 0xFF) or
            ((bytes[at + 1].toInt() and 0xFF) shl 8) or
            ((bytes[at + 2].toInt() and 0xFF) shl 16) or
            ((bytes[at + 3].toInt() and 0xFF) shl 24)

    /** Read only the header, for showing duration and channel count quickly. */
    fun peek(file: File): Triple<Int, Int, Int> {
        val header = ByteArray(minOf(44, file.length().toInt()))
        RandomAccessFile(file, "r").use { it.readFully(header) }
        if (tag(header, 0) != "RIFF") throw UnsupportedFormat("not a RIFF/WAVE file")
        val channelCount = readShortLE(header, 22)
        val sampleRate = readIntLE(header, 24)
        val dataSize = readIntLE(header, 40)
        val bits = readShortLE(header, 34)
        val frames = if (bits > 0) dataSize / (channelCount * (bits / 8)) else 0
        return Triple(channelCount, sampleRate, frames)
    }
}
