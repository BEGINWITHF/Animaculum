package org.animaculum.device

import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioTrack
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL
import kotlin.math.PI
import kotlin.math.sin

/**
 * CAP-9: the way back.  The host says one thing - play these notes - and the
 * phone does it.
 *
 * Why a tone and not speech: the bot has no words to say.  It has no stored
 * language (IO-6) and no lexicon, so what it can put out is prosody - pitch,
 * length, contour - exactly the channel a baby has before it has words.  The
 * host decides the notes from its own body state; this class is only the
 * larynx.
 *
 * Why the device pulls instead of the host pushing: a phone is not a server.
 * It has no listening port and no address the host could reach reliably, so
 * the device asks "anything for me?" on the same connection direction it
 * already uses for observations.  A command that nobody collects expires on
 * the host, because a cry from a minute ago is about nothing.
 */
class Voice(private val cfg: UplinkConfig) {

    @Volatile private var running = false
    private var thread: Thread? = null
    private var onConfig: ((JSONObject?) -> Unit)? = null

    fun start(onConfig: ((JSONObject?) -> Unit)? = null) {
        if (running) return
        this.onConfig = onConfig
        running = true
        thread = Thread({ poll() }, "voice").also { it.start() }
    }

    fun stop() {
        running = false
        thread = null
    }

    private fun poll() {
        while (running) {
            try {
                val body = fetch()
                if (body != null) speak(body)
            } catch (exc: Exception) {
                // A host that is off is the normal case, not a crash.
                Trace.note("voice: ${exc.javaClass.simpleName}")
            }
            try {
                Thread.sleep(POLL_MS)
            } catch (_: InterruptedException) {
                return
            }
        }
    }

    private fun fetch(): String? {
        val url = URL("http://${cfg.host}:${cfg.port}$PATH")
        val connection = url.openConnection() as HttpURLConnection
        try {
            connection.requestMethod = "GET"
            connection.connectTimeout = TIMEOUT_MS
            connection.readTimeout = TIMEOUT_MS
            connection.setRequestProperty("Authorization", "Bearer ${cfg.token}")
            if (connection.responseCode != 200) return null
            return connection.inputStream.bufferedReader().use { it.readText() }
        } finally {
            connection.disconnect()
        }
    }

    private fun speak(json: String) {
        val commands = JSONObject(json).optJSONArray("commands") ?: return
        for (i in 0 until commands.length()) {
            val command = commands.getJSONObject(i)
            val kind = command.optString("cmd")
            if (kind == "config") {
                // CAP-10: the operator turned a knob.  This is not a voice.
                onConfig?.invoke(command.optJSONObject("set"))
                continue
            }
            if (kind != "tone") {
                if (kind != "say") continue
                // CAP-11: a learned sound, reproduced as partials.
                say(command.optDouble("f1", 0.0),
                    command.optDouble("f2", 0.0),
                    command.optInt("ms", 250))
                continue
            }
            val notes = command.optJSONArray("notes") ?: continue
            Trace.note("voice: ${command.optString("call")}")
            for (j in 0 until notes.length()) {
                val note = notes.getJSONArray(j)
                play(note.getInt(0), note.getInt(1))
                if (!running) return
            }
        }
    }

    /**
     * A learned sound, made the way a person makes one.
     *
     * Not partials at band energies any more: a glottal pulse train through
     * two resonances at F1 and F2 is the source-filter model of a vowel
     * (Fant 1960), and it is what the ear that learned the sound expects to
     * hear back. The numbers come from the host; this class is only the
     * vocal tract.
     */
    private fun say(f1: Double, f2: Double, milliseconds: Int) {
        if (f1 <= 0 || f2 <= 0) return
        val rate = SAMPLE_RATE
        val count = maxOf(1, rate * milliseconds / 1000)
        val source = DoubleArray(count)
        val period = maxOf(1, (rate / 120.0).toInt())
        var index = 0
        while (index < count) {
            source[index] = 1.0
            index += period
        }
        val shaped = resonant(resonant(source, rate, f1, 90.0), rate, f2, 110.0)

        var peak = 0.0
        for (value in shaped) peak = maxOf(peak, kotlin.math.abs(value))
        if (peak <= 0.0) return

        val samples = ShortArray(count)
        val fade = minOf(count / 4, rate / 100)
        for (k in 0 until count) {
            val envelope = when {
                k < fade -> k.toDouble() / fade
                k > count - fade -> (count - k).toDouble() / fade
                else -> 1.0
            }
            samples[k] = (shaped[k] / peak * AMPLITUDE * 0.8 * envelope)
                .toInt().toShort()
        }
        write(samples, milliseconds)
    }

    /** One two-pole resonance, the smallest thing that makes a formant. */
    private fun resonant(input: DoubleArray, rate: Int, hz: Double,
                         bandwidth: Double): DoubleArray {
        val r = kotlin.math.exp(-Math.PI * bandwidth / rate)
        val theta = 2.0 * Math.PI * hz / rate
        val a1 = 2.0 * r * kotlin.math.cos(theta)
        val a2 = -r * r
        val out = DoubleArray(input.size)
        for (n in input.indices) {
            val previous = if (n > 0) out[n - 1] else 0.0
            val before = if (n > 1) out[n - 2] else 0.0
            out[n] = input[n] + a1 * previous + a2 * before
        }
        return out
    }

    private fun write(samples: ShortArray, milliseconds: Int) {
        val track = AudioTrack(
            AudioManager.STREAM_MUSIC, SAMPLE_RATE,
            AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_16BIT,
            samples.size * 2, AudioTrack.MODE_STATIC,
        )
        try {
            track.write(samples, 0, samples.size)
            track.play()
            Thread.sleep(milliseconds.toLong())
        } finally {
            runCatching { track.stop() }
            track.release()
        }
    }

    /** A sine with a short fade at each end, so it does not click. */
    private fun play(hz: Int, milliseconds: Int) {
        if (hz <= 0) {
            Thread.sleep(milliseconds.toLong())
            return
        }
        val rate = SAMPLE_RATE
        val count = maxOf(1, rate * milliseconds / 1000)
        val samples = ShortArray(count)
        val fade = minOf(count / 4, rate / 100)      // 10 ms
        for (k in 0 until count) {
            val envelope = when {
                k < fade -> k.toDouble() / fade
                k > count - fade -> (count - k).toDouble() / fade
                else -> 1.0
            }
            val value = sin(2.0 * PI * hz * k / rate) * AMPLITUDE * envelope
            samples[k] = value.toInt().toShort()
        }

        val track = AudioTrack(
            AudioManager.STREAM_MUSIC, rate,
            AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_16BIT,
            samples.size * 2, AudioTrack.MODE_STATIC,
        )
        try {
            track.write(samples, 0, samples.size)
            track.play()
            Thread.sleep(milliseconds.toLong())
        } finally {
            runCatching { track.stop() }
            track.release()
        }
    }

    companion object {
        // The same route the host serves (core/uplink.py: COMMANDS_PATH).
        const val PATH = "/v1/commands"
        private const val POLL_MS = 2_000L
        private const val TIMEOUT_MS = 5_000
        private const val SAMPLE_RATE = 22_050
        private const val AMPLITUDE = 9_000.0       // quiet: a phone speaker
    }
}
