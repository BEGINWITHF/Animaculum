package org.animaculum.device

import java.net.HttpURLConnection
import java.net.URL
import java.util.Locale

/**
 * CAP-5, in full: HTTP/REST over TCP, one POST per observation.
 *
 * Two things this class deliberately does not do.  It does not look at what
 * it sends - no resize, no crop, no score, nothing that would be analysis
 * (CAP-7).  And it does not read what comes back: the host answers
 * `{"ok": true}` and nothing else, and this class only asks whether the
 * status was 200, so a device cannot learn how the host judged it even by
 * accident.  `test_the_reply_says_nothing_about_the_gate` is the rule, and
 * not reading the body is how it is kept here.
 *
 * The capturedAtMs argument is what makes a backlog possible: the phone
 * keeps what it saw while the host was off and stamps each observation
 * with when it saw it.  The host stamps the memory the same way, so a day
 * of a phone's walking around is a day of events rather than one crowded
 * moment on the host's clock (test_uplink:
 * `test_a_late_observation_is_stamped_by_when_it_was_seen`).
 */
class Uplink(private val cfg: UplinkConfig) {

    /**
     * Why the last send did not work, in the host's own words.
     *
     * `false` alone was a mistake we paid for: a cleartext connection that
     * Android refused, a wrong token (401) and a host that is off all looked
     * identical on screen, and "host unreachable" sent us to the firewall for
     * an afternoon when the truth was one line inside `openConnection`.
     * Nothing here is perception - an exception message or a status code
     * says what the wire did, never what the camera saw (CAP-7).
     */
    @Volatile
    var lastFailure: String? = null
        private set

    /**
     * Ship one observation.  True when it reached the host, false when it
     * did not - and false is what the queue retries on.
     */
    fun push(
        contentType: String,
        body: ByteArray,
        capturedAtMs: Long,
        sampleRate: Int? = null,
        channels: Int? = null,
        observationId: String? = null,
    ): Boolean {
        val url = URL("http://${cfg.host}:${cfg.port}$PATH")
        val connection = url.openConnection() as HttpURLConnection
        try {
            connection.requestMethod = "POST"
            connection.doOutput = true
            connection.connectTimeout = TIMEOUT_MS
            connection.readTimeout = TIMEOUT_MS
            connection.setRequestProperty("Authorization", "Bearer ${cfg.token}")
            connection.setRequestProperty("Content-Type", contentType)
            connection.setRequestProperty("X-Device-Id", cfg.deviceId)
            // Seconds, not milliseconds: the host reads this as epoch seconds
            // (found 2026-10-31 - every frame was arriving "from the future"
            // and being clamped to now, which switched the backlog off).
            connection.setRequestProperty(
                "X-Captured-At", String.format(Locale.US, "%.3f", capturedAtMs / 1000.0)
            )
            sampleRate?.let { connection.setRequestProperty("X-Sample-Rate", it.toString()) }
            channels?.let { connection.setRequestProperty("X-Channels", it.toString()) }
            observationId?.let {
                connection.setRequestProperty("X-Observation-Id", it)
            }
            connection.setFixedLengthStreamingMode(body.size)

            connection.outputStream.use { it.write(body) }

            // The status only.  Whatever else the host said stays unread.
            val code = connection.responseCode
            lastFailure = if (code == 200) null else "http $code"
            return code == 200
        } catch (exc: java.io.IOException) {
            // A host that is off is the normal case for this app, not an
            // error.  This used to escape the uploader thread and take the
            // whole process with it - pressing Start with the computer off
            // closed the app instantly, which is the bug the author hit on
            // 2026-10-29.  A failed send is a false, and the queue retries.
            lastFailure = "io ${exc.javaClass.simpleName}: ${exc.message}"
            return false
        } finally {
            connection.disconnect()
        }
    }

    /** The queue's shape, so the service need not unpack it twice. */
    fun tryPush(item: Observation): Boolean = push(
        contentType = item.contentType,
        body = item.body,
        capturedAtMs = item.capturedAtMs,
        sampleRate = item.sampleRate,
        channels = item.channels,
        observationId = item.id,
    )

    companion object {
        // The same route the Python device posts to.
        const val PATH = "/v1/observations"
        private const val TIMEOUT_MS = 10_000
    }
}

data class UplinkConfig(
    val host: String,
    val port: Int,
    val token: String,
    val deviceId: String,
)
