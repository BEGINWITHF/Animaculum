package org.animaculum.device

import android.content.Context
import android.graphics.ImageFormat
import android.hardware.camera2.CameraAccessException
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.media.ImageReader
import android.os.Handler
import android.os.HandlerThread
import android.util.Size
import java.nio.ByteBuffer
import kotlin.math.abs

/**
 * The sense organ, running in the foreground.
 *
 * It used to be a foreground Service, and every part of that was wrong for
 * this app on this phone: Android 12 forbids starting a camera foreground
 * service from the background, so the restart after a kill crashed in a
 * loop; the OEM battery managers kill it anyway; and a camera opened and
 * closed by the system's restarts is exactly the cycle that gets flagged as
 * abnormal.  The author settled it on 2026-10-29: "软件不一定要切后台，
 * 它一直在前台也是可以的" - so it runs where it was always allowed to run,
 * in a visible Activity, and stops when that Activity is gone.
 *
 * What that buys, and what it costs:
 *
 *   buys   no foreground service, no service notification, no wake lock,
 *          no restart alarm, no background-camera restrictions - every one
 *          of the crashes and every flag went with them
 *   costs  the screen stays on and the app stays in front; switched away,
 *          it stops.  That is the whole trade, and it is the author's.
 *
 * Nothing here analyses anything (CAP-7).  It captures raw bytes and hands
 * them to the queue; no preview, no score, no log of what was in frame.
 */
class Collector(private val context: Context) {

    private val queue = ObservationQueue()
    private val uplink = Uplink(Settings.read(context))

    // CAP-9: the phone is also the bot's mouth.  It polls the host for a tone
    // while it is collecting; stop the collector and the voice stops too.
    private var voice: Voice? = null

    @Volatile private var running = false

    // CAP-10: live settings, changeable from the operator panel.  The voice
    // poller writes these; the capture and audio loops read them each cycle.
    @Volatile private var captureIntervalMs = CAPTURE_INTERVAL_MS
    @Volatile private var audioIdleMs = AUDIO_IDLE_MS
    // A new height is stored now and used when the reader is opened, i.e. on
    // the next Start.  Changing it under a live capture session would mean
    // tearing the session down for a cosmetic change.
    @Volatile private var frameHeight = FRAME_HEIGHT

    private var camera: CameraDevice? = null
    private var imageReader: ImageReader? = null
    private var captureSession: CameraCaptureSession? = null
    private var audioRecord: AudioRecord? = null

    private var captureThread: HandlerThread? = null
    private var captureLooper: Handler? = null

    fun start() {
        if (running) return
        running = true
        Trace.note("collector start")

        captureThread = HandlerThread("capture").also { it.start() }
        captureLooper = Handler(captureThread!!.looper)

        startUploader()
        startMicrophone()
        startCamera()

        voice = Voice(Settings.read(context)).also { mouth ->
            mouth.start { changes ->
                // CAP-10: the panel can turn these while the bot runs.
                changes?.let {
                    if (it.has("capture_interval_ms")) {
                        captureIntervalMs = it.getInt("capture_interval_ms").toLong()
                    }
                    if (it.has("audio_idle_ms")) {
                        audioIdleMs = it.getInt("audio_idle_ms").toLong()
                    }
                    if (it.has("frame_height")) {
                        frameHeight = it.getInt("frame_height").coerceIn(240, 1080)
                    }
                    // Frame size is fixed when the reader opens, so a new
                    // height takes effect at the next Start, not now.
                    Trace.note(
                        "config: interval=$captureIntervalMs audio_idle=$audioIdleMs " +
                            "frame_height=$frameHeight"
                    )
                }
            }
        }
    }

    fun stop() {
        if (!running) return
        running = false
        Trace.note("collector stop")

        voice?.stop()
        voice = null

        closeCamera()
        audioRecord?.let {
            runCatching { it.stop() }
            it.release()
        }
        audioRecord = null
        captureThread?.quitSafely()
        captureThread = null
        captureLooper = null
    }

    fun status(): String {
        val s = queue.status()
        return "queued ${s.queued} (${s.bytes / 1024} kB), dropped ${s.dropped}"
    }

    // -- what crosses back ------------------------------------------------

    private fun startUploader() = Thread {
        var held: Observation? = null
        var failures = 0
        while (running) {
            val item = held ?: queue.take()
            if (item == null) {
                Thread.sleep(200)
                continue
            }
            // Nothing one send can do may end the process.  The IOException
            // is handled inside Uplink; this is the belt to those braces, so
            // any other surprise becomes a failed send as well.
            val sent = runCatching { uplink.tryPush(item) }
                .onFailure { Trace.note("send threw: $it") }
                .getOrDefault(false)

            if (sent) {
                Trace.note("sent ${item.contentType} ${item.body.size}B")
                failures = 0
                held = null
            } else {
                failures++
                // Once, then sparsely: a host that is off is the normal
                // case, not an incident, and a line a second would bury
                // whatever the camera said.  The reason goes in the line,
                // because "unreachable" was a guess that cost an afternoon.
                if (failures == 1 || failures % 30 == 0) {
                    Trace.note("send failed x$failures (${uplink.lastFailure ?: "unknown"})")
                }
                held = item
                Thread.sleep(RETRY_MS)
            }
        }
    }.start()

    // -- hearing -----------------------------------------------------------

    private fun startMicrophone() = Thread {
        val rate = AUDIO_RATE
        val minBuffer = AudioRecord.getMinBufferSize(
            rate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
        if (minBuffer <= 0) {
            Trace.note("microphone unavailable (no buffer size)")
            return@Thread
        }

        val record = try {
            AudioRecord(
                MediaRecorder.AudioSource.MIC, rate,
                AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT,
                maxOf(minBuffer, AUDIO_SAMPLE_MS * rate / 1000 * 2),
            )
        } catch (exc: Exception) {
            // IllegalArgumentException is what a device that cannot give us
            // this rate or buffer size says; SecurityException is what a
            // refused permission says.  Either way the ear is off - and
            // either way it must not take the process down with it.
            Trace.note("microphone unavailable: $exc")
            return@Thread
        }
        audioRecord = record

        val wanted = AUDIO_SAMPLE_MS * rate / 1000 * 2   // bytes: 16 bit mono
        val buffer = ByteArray(wanted)
        try {
            record.startRecording()
            Trace.note("microphone recording")
            while (running) {
                val capturedAtMs = System.currentTimeMillis()
                var read = 0
                while (read < wanted && running) {
                    val got = record.read(buffer, read, wanted - read)
                    if (got <= 0) break
                    read += got
                }
                if (read < wanted) break
                queue.add(
                    Observation(
                        contentType = "audio/pcm",
                        body = buffer.copyOf(read),
                        capturedAtMs = capturedAtMs,
                        sampleRate = rate,
                        channels = 1,
                    )
                )
                Thread.sleep(audioIdleMs)
            }
        } catch (exc: Exception) {
            Trace.note("microphone stopped: $exc")
        } finally {
            runCatching { record.stop() }
        }
    }.start()

    // -- seeing ------------------------------------------------------------

    private fun startCamera() {
        val manager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
        val id = runCatching {
            manager.cameraIdList.firstOrNull { id ->
                manager.getCameraCharacteristics(id)
                    .get(CameraCharacteristics.LENS_FACING) ==
                    CameraCharacteristics.LENS_FACING_BACK
            } ?: manager.cameraIdList.firstOrNull()
        }.getOrNull() ?: run {
            Trace.note("no camera on this device")
            return
        }

        val frameSize = chooseFrameSize(manager, id)
        Trace.note("camera size ${frameSize.width}x${frameSize.height}")
        imageReader = ImageReader.newInstance(
            frameSize.width, frameSize.height, ImageFormat.JPEG, 2
        ).also { reader ->
            reader.setOnImageAvailableListener({ r ->
                val image = r.acquireLatestImage() ?: return@setOnImageAvailableListener
                try {
                    queue.add(
                        Observation(
                            contentType = "image/jpeg",
                            body = image.planes[0].buffer.toByteArray(),
                            capturedAtMs = System.currentTimeMillis(),
                        )
                    )
                } finally {
                    image.close()
                }
            }, captureLooper)
        }

        try {
            manager.openCamera(id, object : CameraDevice.StateCallback() {
                override fun onOpened(device: CameraDevice) {
                    Trace.note("camera opened (id=$id)")
                    camera = device
                    val surface = imageReader?.surface ?: return
                    try {
                        device.createCaptureSession(
                            listOf(surface),
                            object : CameraCaptureSession.StateCallback() {
                                override fun onConfigured(session: CameraCaptureSession) {
                                    Trace.note("capture session ready")
                                    captureSession = session
                                    scheduleFrames()
                                }
                                override fun onConfigureFailed(s: CameraCaptureSession) {
                                    Trace.note(
                                        "capture session FAILED (size " +
                                            "${frameSize.width} x ${frameSize.height} unsupported?)"
                                    )
                                }
                            },
                            captureLooper,
                        )
                    } catch (exc: Exception) {
                        Trace.note("createCaptureSession threw: $exc")
                    }
                }

                override fun onDisconnected(device: CameraDevice) {
                    Trace.note("camera DISCONNECTED")
                    device.close(); camera = null
                }

                override fun onError(device: CameraDevice, error: Int) {
                    Trace.note("camera ERROR $error")
                    device.close(); camera = null
                }
            }, captureLooper)
        } catch (exc: Exception) {
            Trace.note("openCamera refused: $exc")
        }
    }

    /**
     * The supported JPEG size closest to the requested height, preferring
     * 4:3 so the picture does not jump shape when only the height is set.
     * Returns the old 960x720 if the device will not tell us its sizes.
     */
    private fun chooseFrameSize(manager: CameraManager, id: String): Size {
        val fallback = Size(FRAME_WIDTH, FRAME_HEIGHT)
        val sizes = runCatching {
            manager.getCameraCharacteristics(id)
                .get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
                ?.getOutputSizes(ImageFormat.JPEG)
                ?.toList()
        }.getOrNull().orEmpty()
        if (sizes.isEmpty()) return fallback

        val exact = sizes.filter { it.height == frameHeight }
            .minByOrNull { abs(it.width.toFloat() / it.height - 4f / 3f) }
        if (exact != null) return exact

        return sizes.minByOrNull {
            abs(it.height - frameHeight) * 10.0f +
                abs(it.width.toFloat() / it.height - 4f / 3f) * 100.0f
        } ?: fallback
    }

    private fun scheduleFrames() {
        if (!running) return
        val device = camera ?: return
        val session = captureSession ?: return
        val surface = imageReader?.surface ?: return

        try {
            // Preview template, not still capture: the still template reaches
            // for the flash in a dim room and hunts focus every time, which
            // is what made the phone blink at the world.
            val request = device.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW)
                .apply {
                    addTarget(surface)
                    runCatching {
                        set(CaptureRequest.CONTROL_AF_MODE,
                            CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
                    }
                    runCatching {
                        set(CaptureRequest.FLASH_MODE, CaptureRequest.FLASH_MODE_OFF)
                    }
                }.build()
            session.capture(request, null, captureLooper)
        } catch (exc: CameraAccessException) {
            Trace.note("capture failed: $exc")
            return
        }
        captureLooper?.postDelayed({ if (running) scheduleFrames() },
            captureIntervalMs)
    }

    private fun closeCamera() {
        runCatching { captureSession?.close() }
        runCatching { camera?.close() }
        captureSession = null
        camera = null
        imageReader?.close()
        imageReader = null
    }

    companion object {
        // Sampling, aligned to the human fixation rate rather than to a
        // security camera: a person takes three or four fixations a second
        // (Rayner 1998), not one frame every ten seconds.  Four a second is
        // that rate.  The cost is bandwidth, and it is stated in
        // android/README.md rather than hidden here.
        private const val CAPTURE_INTERVAL_MS = 250L

        // One second of sound every three, because continuous PCM is the
        // expensive half: 44.1 kHz mono is 88 kB/s, and a phone uploads it.
        private const val AUDIO_SAMPLE_MS = 1_000
        private const val AUDIO_IDLE_MS = 2_000L
        private const val AUDIO_RATE = 44_100
        private const val RETRY_MS = 2_000L

        // 960x720 rather than 1280x960: at four frames a second the frame
        // size is what decides the bill, and the bot's descriptor is 19
        // numbers whether the picture is a megapixel or a third of one.
        private const val FRAME_WIDTH = 960
        private const val FRAME_HEIGHT = 720
    }
}

private fun ByteBuffer.toByteArray(): ByteArray {
    rewind()
    val out = ByteArray(remaining())
    get(out)
    return out
}
