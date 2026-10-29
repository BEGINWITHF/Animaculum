package org.anicebot.device

import android.app.AlarmManager
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.graphics.ImageFormat
import android.os.PowerManager
import android.os.SystemClock
import android.hardware.camera2.CameraAccessException
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.ImageReader
import android.media.MediaRecorder
import android.os.Build
import android.os.IBinder
import java.nio.ByteBuffer

/**
 * The sense organ itself (CAP-7): it captures and it ships, and it does
 * nothing else with what it saw.
 *
 * It runs as a foreground service because the whole point of this app is
 * that the computer is not on all day, so the collecting has to survive the
 * screen going off and the app being backgrounded.  Killing it is done from
 * the notification, the same way a torch or a recorder is killed.
 *
 * Two numbers govern how much it collects, and both are engineering choices
 * with the arithmetic written down rather than hidden:
 *
 *   CAPTURE_INTERVAL_MS  a frame every 10 s.  At roughly 30 kB a JPEG that
 *                        is about 11 MB an hour, so a day fits.
 *   AUDIO_SAMPLE_MS      one second of audio per interval, not continuous
 *                        audio.  Continuous 44.1 kHz mono is 88 kB/s, which
 *                        is 2.5 GB over sixteen hours - no phone keeps that,
 *                        and the host could not have taken it either.  A
 *                        second in ten is a sample of what the room sounded
 *                        like, which is what a memory of a sound is.
 *
 * Both are ASSUMPTIONS in the engineering sense - no paper says ten seconds
 * - and both are meant to be changed on the device that has to live with
 * them.  IO-5 is the reason neither of them writes a file: a frame becomes
 * a byte array, is handed to the queue, and is gone.
 */
class CollectorService : Service() {

    private lateinit var config: UplinkConfig
    private val queue = ObservationQueue()
    private val uplink by lazy { Uplink(config) }

    @Volatile private var running = false

    private var camera: CameraDevice? = null
    private var imageReader: ImageReader? = null
    private var captureSession: CameraCaptureSession? = null
    private var audioRecord: AudioRecord? = null
    private var wakeLock: PowerManager.WakeLock? = null
    private var restartAlarm: PendingIntent? = null

    private lateinit var captureHandler: android.os.HandlerThread
    private lateinit var captureLooper: android.os.Handler

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        config = Settings.read(this)
        captureHandler = android.os.HandlerThread("capture").also { it.start() }
        captureLooper = android.os.Handler(captureHandler.looper)
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (running) return START_STICKY
        running = true

        startForegroundNotification()
        holdWakeLock()
        scheduleRestartCheck()

        startUploader()
        startMicrophone()
        startCamera()
        return START_STICKY
    }

    override fun onDestroy() {
        running = false
        closeCamera()
        audioRecord?.let {
            try { it.stop() } catch (_: IllegalStateException) {}
            it.release()
        }
        captureHandler.quitSafely()
        wakeLock?.let { if (it.isHeld) it.release() }
        wakeLock = null
        restartAlarm?.let { pending ->
            (getSystemService(AlarmManager::class.java))?.cancel(pending)
        }
        restartAlarm = null
        super.onDestroy()
    }

    /**
     * Hold the CPU for a moment, not for the life of the process.
     *
     * A wake lock taken with no timeout and never released is the one thing
     * a battery manager watches for, and One UI calls that out as an
     * abnormal app - correctly: a process that never lets the CPU sleep is
     * a process that never lets the phone sleep.  So the lock is taken with
     * a timeout and re-taken around each piece of work: long enough to
     * capture and to send, short enough that a killed service leaves
     * nothing held behind.
     */
    private fun holdWakeLock() {
        val manager = getSystemService(Context.POWER_SERVICE) as PowerManager
        val lock = wakeLock ?: manager.newWakeLock(
            PowerManager.PARTIAL_WAKE_LOCK, "a-nice-bot:collector"
        ).apply {
            setReferenceCounted(false)
            wakeLock = this
        }
        if (!lock.isHeld) lock.acquire(WAKE_LOCK_MS)
    }

    /**
     * Come back and check on ourselves.
     *
     * START_STICKY asks the system to restart us and on stock Android it
     * mostly does.  On the skins that kill hardest - MIUI, EMUI, ColorOS -
     * a backgrounded app is killed outright and nothing brings it back,
     * which is the other half of the same report.  A quiet alarm re-posting
     * the start intent is the one thing an app can do about that: if we are
     * still running, onStartCommand sees `running` and does nothing; if we
     * are not, this is the restart.
     */
    private fun scheduleRestartCheck() {
        val intent = Intent(this, CollectorService::class.java)
        val pending = PendingIntent.getService(
            this, RESTART_REQUEST, intent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
        restartAlarm = pending
        val alarm = getSystemService(AlarmManager::class.java) ?: return
        // Inexact on purpose: an exact alarm needs SCHEDULE_EXACT_ALARM and
        // would be the first thing the battery manager took off us.
        alarm.setAndAllowWhileIdle(
            AlarmManager.RTC_WAKEUP,
            SystemClock.elapsedRealtime() + RESTART_CHECK_MS,
            pending,
        )
    }

    // -- what crosses back ------------------------------------------------

    private fun startUploader() = Thread {
        // One observation at a time, in the order they were seen.  A
        // failure keeps the head of the queue and tries again rather than
        // dropping it: the host being off is the normal case here, not an
        // error.
        var held: Observation? = null
        while (running) {
            val item = held ?: queue.take()
            if (item == null) {
                Thread.sleep(200)
                continue
            }
            // A network call is the other place the CPU wants to be awake,
            // and the other place the lock is re-taken for a moment.
            holdWakeLock()
            if (uplink.tryPush(item)) {
                held = null
            } else {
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
        if (minBuffer <= 0) return@Thread

        val record = try {
            AudioRecord(
                MediaRecorder.AudioSource.MIC, rate,
                AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT,
                maxOf(minBuffer, AUDIO_SAMPLE_MS * rate / 1000 * 2),
            )
        } catch (_: SecurityException) {
            return@Thread
        }
        audioRecord = record

        val wanted = AUDIO_SAMPLE_MS * rate / 1000 * 2   // bytes: 16 bit mono
        val buffer = ByteArray(wanted)
        try {
            record.startRecording()
            while (running) {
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
                        capturedAtMs = System.currentTimeMillis(),
                        sampleRate = rate,
                        channels = 1,
                    )
                )
                Thread.sleep(AUDIO_IDLE_MS)
            }
        } catch (_: SecurityException) {
            // No permission: the device stays a one-eyed device.
        } finally {
            try { record.stop() } catch (_: IllegalStateException) {}
        }
    }.start()

    // -- seeing ------------------------------------------------------------

    private fun startCamera() {
        val manager = getSystemService(Context.CAMERA_SERVICE) as CameraManager
        val id = runCatching {
            manager.cameraIdList.firstOrNull { id ->
                manager.getCameraCharacteristics(id)
                    .get(CameraCharacteristics.LENS_FACING) ==
                    CameraCharacteristics.LENS_FACING_BACK
            } ?: manager.cameraIdList.firstOrNull()
        }.getOrNull() ?: return

        imageReader = ImageReader.newInstance(
            FRAME_WIDTH, FRAME_HEIGHT, ImageFormat.JPEG, 2
        ).also { reader ->
            reader.setOnImageAvailableListener({ r ->
                val image = r.acquireLatestImage() ?: return@setOnImageAvailableListener
                try {
                    val bytes = image.planes[0].buffer.toByteArray()
                    queue.add(
                        Observation(
                            contentType = "image/jpeg",
                            body = bytes,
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
                    camera = device
                    val surface = imageReader!!.surface
                    try {
                        device.createCaptureSession(
                            listOf(surface),
                            object : CameraCaptureSession.StateCallback() {
                                override fun onConfigured(session: CameraCaptureSession) {
                                    captureSession = session
                                    scheduleFrames()
                                }
                                override fun onConfigureFailed(s: CameraCaptureSession) {}
                            },
                            captureLooper,
                        )
                    } catch (_: CameraAccessException) {
                    } catch (_: SecurityException) {
                    }
                }

                override fun onDisconnected(device: CameraDevice) {
                    device.close(); camera = null
                }

                override fun onError(device: CameraDevice, error: Int) {
                    device.close(); camera = null
                }
            }, captureLooper)
        } catch (_: CameraAccessException) {
        } catch (_: SecurityException) {
        }
    }

    private fun scheduleFrames() {
        val device = camera ?: return
        val session = captureSession ?: return
        val surface = imageReader?.surface ?: return

        // Re-taken each round: the lock covers the work, not the process.
        holdWakeLock()

        try {
            // TEMPLATE_PREVIEW, and not TEMPLATE_STILL_CAPTURE.  The still
            // template is what flashed: it asks auto-exposure for a still,
            // which reaches for the flash in a dim room and hunts focus
            // every time - the camera blinked at the world ten times a
            // minute and lit up the room while it did.  A preview request
            // with continuous picture focus leaves the flash off and keeps
            // the focus settled; the JPEG surface receives it just the same.
            val request = device.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW)
                .apply {
                    addTarget(surface)
                    // Not every device exposes these on a preview template,
                    // and a camera that refuses to build the request loses
                    // the frame rather than the whole stream.
                    runCatching {
                        set(CaptureRequest.CONTROL_AF_MODE,
                            CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
                    }
                    runCatching {
                        set(CaptureRequest.FLASH_MODE,
                            CaptureRequest.FLASH_MODE_OFF)
                    }
                }.build()
            session.capture(request, null, captureLooper)
        } catch (_: CameraAccessException) {
            return
        }
        captureLooper.postDelayed({ if (running) scheduleFrames() }, CAPTURE_INTERVAL_MS)
    }

    private fun closeCamera() {
        runCatching { captureSession?.close() }
        runCatching { camera?.close() }
        captureSession = null
        camera = null
        imageReader?.close()
        imageReader = null
    }

    // -- notification ------------------------------------------------------

    private fun startForegroundNotification() {
        val manager = getSystemService(NotificationManager::class.java)
        if (Build.VERSION.SDK_INT >= 26) {
            val channel = NotificationChannel(
                CHANNEL_ID, "Collecting", NotificationManager.IMPORTANCE_LOW
            )
            manager.createNotificationChannel(channel)
        }
        val notification = Notification.Builder(this, CHANNEL_ID)
            .setContentTitle("Collecting for A_Nice_Bot")
            .setContentText("Seeing and hearing until the host comes back.")
            .setSmallIcon(android.R.drawable.ic_menu_camera)
            .build()

        if (Build.VERSION.SDK_INT >= 29) {
            startForeground(
                NOTIFICATION_ID, notification,
                ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA or
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE,
            )
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }
    }

    companion object {
        private const val CHANNEL_ID = "collector"
        private const val NOTIFICATION_ID = 1

        // ASSUMPTION (engineering): one frame every ten seconds keeps a day
        // of collecting inside the cache - see the class comment for the
        // arithmetic.  Nothing in the psychology literature covers this;
        // it is a storage budget.
        private const val CAPTURE_INTERVAL_MS = 10_000L
        private const val AUDIO_SAMPLE_MS = 1_000
        private const val AUDIO_IDLE_MS = 9_000L
        private const val AUDIO_RATE = 44_100
        private const val RETRY_MS = 2_000L
        private const val WAKE_LOCK_MS = 30_000L
        private const val RESTART_REQUEST = 2
        private const val RESTART_CHECK_MS = 15 * 60 * 1000L
        private const val FRAME_WIDTH = 1280
        private const val FRAME_HEIGHT = 960
    }
}

private fun ByteBuffer.toByteArray(): ByteArray {
    rewind()
    val out = ByteArray(remaining())
    get(out)
    return out
}
