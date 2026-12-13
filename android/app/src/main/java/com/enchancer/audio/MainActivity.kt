package com.enchancer.audio

import android.app.Activity
import android.content.Intent
import android.graphics.Typeface
import android.net.Uri
import android.os.Bundle
import android.provider.OpenableColumns
import android.view.Gravity
import android.view.View
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import com.enchancer.audio.dsp.Room
import com.enchancer.audio.io.WavIo
import java.io.File
import java.util.concurrent.Executors
import kotlin.concurrent.thread

/**
 * The whole app: pick a recording, measure the room from it, decide, save.
 *
 * Built in code rather than with XML layouts and a view binding, because the
 * screen is three buttons and two paragraphs of text. A layout file would add
 * generated classes and a binding step to a project that has no other reason to
 * depend on them.
 *
 * The measure/apply split is the point of the design, so the UI enforces it
 * literally: the "remove echo" button stays disabled until a measurement has
 * been made *and* has proved itself. A user cannot accidentally run a
 * correction based on nothing.
 */
class MainActivity : Activity() {

    private lateinit var status: TextView
    private lateinit var detail: TextView
    private lateinit var pickButton: Button
    private lateinit var measureButton: Button
    private lateinit var applyButton: Button
    private lateinit var progress: ProgressBar

    private val worker = Executors.newSingleThreadExecutor()

    private var sourceUri: Uri? = null
    private var sourceName: String = ""
    private var audio: WavIo.Audio? = null
    private var profile: Room.RoomProfile? = null

    private val pickRequest = 1001

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(buildLayout())
        setState()
    }

    private fun buildLayout(): View {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(24), dp(32), dp(24), dp(24))
            setBackgroundColor(0xFF15151A.toInt())
        }

        root.addView(TextView(this).apply {
            text = getString(R.string.app_name)
            setTextColor(0xFFFFF7F2.toInt())
            textSize = 28f
            setTypeface(typeface, Typeface.BOLD)
        })

        root.addView(TextView(this).apply {
            text = "Измерение комнаты по самой записи"
            setTextColor(0xFF9A9AA8.toInt())
            textSize = 14f
            setPadding(0, dp(4), 0, dp(20))
        })

        pickButton = button(getString(R.string.pick_file)) { pickFile() }
        root.addView(pickButton)

        root.addView(TextView(this).apply {
            id = View.generateViewId()
            text = getString(R.string.idle)
            setTextColor(0xFFC9C9D4.toInt())
            textSize = 15f
            setPadding(0, dp(20), 0, dp(8))
            setLineSpacing(dp(4).toFloat(), 1f)
        }.also { status = it })

        detail = TextView(this).apply {
            setTextColor(0xFF8E8E9C.toInt())
            textSize = 13f
            setPadding(0, dp(4), 0, dp(16))
            setLineSpacing(dp(3).toFloat(), 1f)
        }
        root.addView(ScrollView(this).apply {
            addView(detail)
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f)
        })

        progress = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
            isIndeterminate = true
            visibility = View.GONE
        }
        root.addView(progress)

        measureButton = button(getString(R.string.measure)) { measure() }
        root.addView(measureButton)

        applyButton = button(getString(R.string.apply)) { apply() }
        root.addView(applyButton)

        return root
    }

    private fun button(label: String, onClick: () -> Unit): Button =
        Button(this).apply {
            text = label
            textSize = 16f
            setOnClickListener { onClick() }
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { setMargins(0, dp(6), 0, dp(6)) }
            gravity = Gravity.CENTER
        }

    private fun dp(value: Int): Int =
        (value * resources.displayMetrics.density).toInt()

    /** Enable and disable buttons to match what is actually known. */
    private fun setState() {
        val hasAudio = audio != null
        val measurable = hasAudio && profile == null
        val canApply = profile?.usable == true
        measureButton.isEnabled = measurable || hasAudio
        applyButton.isEnabled = canApply
        applyButton.alpha = if (canApply) 1f else 0.4f
        measureButton.alpha = if (hasAudio) 1f else 0.4f
    }

    private fun pickFile() {
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "audio/*"
            putExtra(Intent.EXTRA_MIME_TYPES, arrayOf("audio/wav", "audio/x-wav", "audio/wave"))
        }
        startActivityForResult(intent, pickRequest)
    }

    @Deprecated("Uses the platform result callback; a contract would need androidx.activity")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode != pickRequest || resultCode != RESULT_OK) return
        val uri = data?.data ?: return
        sourceUri = uri
        sourceName = displayName(uri)

        // The file is copied into the cache because the decoder needs random
        // access and a content:// URI does not always offer it.
        val target = File(cacheDir, "input.wav")
        showBusy(true, "Читаю файл…")
        worker.execute {
            try {
                contentResolver.openInputStream(uri)?.use { input ->
                    target.outputStream().use { output -> input.copyTo(output) }
                } ?: throw IllegalStateException("не удалось открыть файл")

                val loaded = WavIo.read(target)
                runOnUiThread {
                    audio = loaded
                    profile = null
                    showBusy(false, "")
                    status.text = "Файл: $sourceName\n" +
                        "${"%d:%02d".format((loaded.durationSeconds() / 60).toInt(),
                                            (loaded.durationSeconds() % 60).toInt())} · " +
                        "${loaded.sampleRate} Гц · ${loaded.channelCount} кан."
                    detail.text = ""
                    setState()
                }
            } catch (error: Exception) {
                fail(error)
            }
        }
    }

    private fun displayName(uri: Uri): String {
        contentResolver.query(uri, null, null, null, null)?.use { cursor ->
            val index = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
            if (index >= 0 && cursor.moveToFirst()) return cursor.getString(index)
        }
        return uri.lastPathSegment ?: "запись"
    }

    private fun measure() {
        val loaded = audio ?: return
        showBusy(true, getString(R.string.measuring))
        worker.execute {
            try {
                val mono = toMono(loaded)
                val measured = Room.measureRoom(mono, loaded.sampleRate)
                runOnUiThread {
                    profile = measured
                    showBusy(false, "")
                    status.text = measured.describe()
                    detail.text = buildDetail(measured)
                    setState()
                    if (!measured.usable) {
                        Toast.makeText(this, R.string.not_proven, Toast.LENGTH_LONG).show()
                    }
                }
            } catch (error: Exception) {
                fail(error)
            }
        }
    }

    private fun buildDetail(profile: Room.RoomProfile): String {
        val builder = StringBuilder()
        if (profile.usable) {
            builder.append("Измерение подтверждено: полосы согласны между собой, ")
            builder.append("поэтому хвост можно сократить — прямой звук при этом ")
            builder.append("не трогается.\n\n")
        } else {
            builder.append("Звук изменяться не будет. Без подтверждённого ")
            builder.append("измерения любая правка была бы догадкой.\n\n")
        }
        builder.append("По полосам:\n")
        val edges = profile.bandEdgesHz
        for (index in profile.rt60ByBand.indices) {
            val value = profile.rt60ByBand[index]
            val low = edges[index].toInt()
            val high = edges[index + 1].toInt()
            builder.append("  $low–$high Гц: ")
            builder.append(
                if (value.isFinite()) "${(value * 1000).toInt()} мс\n"
                else "не измерено\n"
            )
        }
        builder.append("\nУверенность: ${(profile.confidence * 100).toInt()}%")
        builder.append("\nСогласие полос: ${(profile.echoDensity * 100).toInt()}%")
        return builder.toString()
    }

    private fun apply() {
        val loaded = audio ?: return
        val measured = profile ?: return
        if (!measured.usable) {
            Toast.makeText(this, R.string.not_proven, Toast.LENGTH_LONG).show()
            return
        }
        showBusy(true, getString(R.string.processing))
        worker.execute {
            try {
                val cleaned = Room.reduceReverb(loaded.channels, loaded.sampleRate,
                                                measured, 0.6)
                val name = sourceName.substringBeforeLast('.') + "_dereverb.wav"
                val output = File(cacheDir, name)
                WavIo.write24(output, cleaned, loaded.sampleRate)
                runOnUiThread {
                    showBusy(false, "")
                    status.text = getString(R.string.saved, name)
                    detail.text = "Сохранено в кеш приложения. " +
                        "Откройте его через «Сохранить в файлы».\n\n" +
                        detail.text
                    share(output)
                }
            } catch (error: Exception) {
                fail(error)
            }
        }
    }

    /** Hand the result to the system so the user can keep it anywhere. */
    private fun share(file: File) {
        val uri = androidx.core.content.FileProvider.getUriForFile(
            this, "$packageName.files", file)
        val intent = Intent(Intent.ACTION_SEND).apply {
            type = "audio/wav"
            putExtra(Intent.EXTRA_STREAM, uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        startActivity(Intent.createChooser(intent, "Сохранить запись"))
    }

    private fun toMono(audio: WavIo.Audio): FloatArray {
        if (audio.channelCount == 1) return audio.channels[0]
        val out = FloatArray(audio.length)
        for (index in 0 until audio.length) {
            var sum = 0.0
            for (channel in audio.channels) sum += channel[index]
            out[index] = (sum / audio.channelCount).toFloat()
        }
        return out
    }

    private fun showBusy(busy: Boolean, message: String) {
        progress.visibility = if (busy) View.VISIBLE else View.GONE
        pickButton.isEnabled = !busy
        measureButton.isEnabled = !busy && audio != null
        applyButton.isEnabled = !busy && profile?.usable == true
        if (busy && message.isNotEmpty()) status.text = message
    }

    private fun fail(error: Exception) {
        runOnUiThread {
            showBusy(false, "")
            status.text = "Ошибка: ${error.message}"
            setState()
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        worker.shutdownNow()
    }
}
