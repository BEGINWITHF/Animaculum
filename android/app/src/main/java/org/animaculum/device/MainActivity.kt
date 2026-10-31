package org.animaculum.device

import android.Manifest
import android.app.Activity
import android.content.pm.PackageManager
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.view.WindowManager
import android.widget.Button
import android.widget.EditText
import android.widget.TextView
import android.widget.Toast

/**
 * Where the phone is told where the host lives, and where collecting is
 * started and stopped.
 *
 * Collecting happens *here*, in the open, and not in a background service.
 * That is the author's decision of 2026-10-29 - "软件不一定要切后台，它一直
 * 在前台也是可以的" - and it is the one that works: every restriction and
 * every kill we ran into belonged to running a camera out of sight.  The
 * cost is stated plainly on the screen: the app has to stay in front.
 *
 * Nothing else happens here.  No preview, no thumbnail, no level meter - all
 * of those would be the device interpreting, and CAP-7 gives that job to the
 * host.  What the screen shows is what the app *did*: whether it is
 * collecting, for how long, what the queue is carrying, and the tail of the
 * trace.  That is a control surface, not a viewfinder.
 */
class MainActivity : Activity() {

    private lateinit var host: EditText
    private lateinit var port: EditText
    private lateinit var token: EditText
    private lateinit var status: TextView
    private lateinit var stateLabel: TextView
    private lateinit var stateDot: TextView
    private lateinit var queueView: TextView
    private lateinit var uptimeView: TextView

    private var collector: Collector? = null
    private var startedAt = 0L
    private val ticker = Handler(Looper.getMainLooper())

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        Trace.init(applicationContext)
        setContentView(R.layout.activity_main)

        host = findViewById(R.id.host)
        port = findViewById(R.id.port)
        token = findViewById(R.id.token)
        status = findViewById(R.id.status)
        stateLabel = findViewById(R.id.stateLabel)
        stateDot = findViewById(R.id.stateDot)
        queueView = findViewById(R.id.queueV)
        uptimeView = findViewById(R.id.uptimeV)

        val cfg = Settings.read(this)
        host.setText(cfg.host)
        port.setText(cfg.port.toString())
        token.setText(cfg.token)

        findViewById<Button>(R.id.save).setOnClickListener {
            Settings.write(this, readForm())
            Toast.makeText(this, "Saved", Toast.LENGTH_SHORT).show()
        }

        findViewById<Button>(R.id.start).setOnClickListener { startCollecting() }
        findViewById<Button>(R.id.stop).setOnClickListener { stopCollecting() }

        requestPermissions()
    }

    override fun onResume() {
        super.onResume()
        ticker.post(::refresh)
    }

    override fun onPause() {
        super.onPause()
        ticker.removeCallbacksAndMessages(null)
    }

    override fun onDestroy() {
        stopCollecting()
        super.onDestroy()
    }

    private fun refresh() {
        val collecting = collector != null
        stateLabel.setText(
            if (collecting) R.string.state_collecting else R.string.state_idle
        )
        stateLabel.setTextColor(
            getColor(if (collecting) R.color.accent else R.color.ink)
        )
        stateDot.setTextColor(
            getColor(if (collecting) R.color.accent else R.color.dim2)
        )
        status.text = statusText()
        queueView.text = collector?.status()
            ?: getString(R.string.queue_placeholder)
        uptimeView.text = if (collecting && startedAt > 0L) {
            val seconds = (SystemClock.elapsedRealtime() - startedAt) / 1000L
            "%02d:%02d:%02d".format(seconds / 3600, (seconds / 60) % 60, seconds % 60)
        } else {
            getString(R.string.uptime_placeholder)
        }
        ticker.postDelayed(::refresh, 2_000)
    }

    private fun startCollecting() {
        val entered = readForm()
        if (entered.host.isBlank() || entered.token.isBlank()) {
            // The host refuses to run on a placeholder (OPEN-7); a device
            // collecting into the void is the same mistake.
            Toast.makeText(
                this, "Host and token are needed before collecting",
                Toast.LENGTH_LONG
            ).show()
            return
        }
        if (!hasPermissions()) {
            requestPermissions()
            Toast.makeText(this, "Camera and microphone first", Toast.LENGTH_LONG).show()
            return
        }
        Settings.write(this, entered)
        if (collector != null) return

        // The screen stays on while collecting.  This is a foreground job
        // now, and a sleeping screen takes the CPU and the camera with it.
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        collector = Collector(applicationContext).also { it.start() }
        startedAt = SystemClock.elapsedRealtime()
        refresh()
    }

    private fun stopCollecting() {
        collector?.stop()
        collector = null
        startedAt = 0L
        window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
    }

    private fun readForm() = UplinkConfig(
        host = host.text.toString().trim(),
        port = port.text.toString().trim().toIntOrNull() ?: Settings.DEFAULT_PORT,
        token = token.text.toString().trim(),
        deviceId = Settings.read(this).deviceId,
    )

    private fun statusText(): String {
        val cfg = Settings.read(this)
        val running = if (collector != null) "collecting" else "stopped"
        val head = if (cfg.host.isBlank()) {
            "Not configured. Set the host and the token, then press Start."
        } else {
            "$running for ${cfg.host}:${cfg.port} as ${cfg.deviceId}."
        }
        val queue = collector?.status()
        return buildString {
            append(head)
            if (queue != null) append("\n").append(queue)
            append("\n\n")
            append(lastTrace())
        }
    }

    /**
     * What the app actually did, on screen.
     *
     * The awkward question is always "why did it stop", and the answer is in
     * a file nobody can reach without a cable.  Showing the tail of it on the
     * way in means a photograph of this screen carries the whole diagnosis.
     */
    private fun lastTrace(): String {
        val lines = Trace.dump().lines().filter { it.isNotBlank() }
        if (lines.isEmpty()) return "Nothing logged yet."
        return lines.takeLast(14).joinToString("\n")
    }

    private fun hasPermissions(): Boolean = WANTED.all {
        checkSelfPermission(it) == PackageManager.PERMISSION_GRANTED
    }

    private fun requestPermissions() {
        val missing = WANTED.filter {
            checkSelfPermission(it) != PackageManager.PERMISSION_GRANTED
        }
        if (missing.isNotEmpty()) requestPermissions(missing.toTypedArray(), PERMISSIONS)
    }

    companion object {
        private const val PERMISSIONS = 1
        private val WANTED = arrayOf(
            Manifest.permission.CAMERA,
            Manifest.permission.RECORD_AUDIO,
        )
    }
}
