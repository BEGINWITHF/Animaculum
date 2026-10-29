package org.anicebot.device

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.widget.Button
import android.widget.EditText
import android.widget.TextView
import android.widget.Toast

/**
 * Where the phone is told where the host lives, and where the collecting is
 * started and stopped.
 *
 * Nothing else happens here.  There is no preview, no thumbnail, no level
 * meter and no log of what was seen - all of those would be the device
 * interpreting what it saw, which is CAP-7's to forbid and this app's to
 * not do.  The one number on screen is how much is waiting for the host.
 */
class MainActivity : Activity() {

    private lateinit var host: EditText
    private lateinit var port: EditText
    private lateinit var token: EditText
    private lateinit var status: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        Trace.init(applicationContext)
        setContentView(R.layout.activity_main)

        host = findViewById(R.id.host)
        port = findViewById(R.id.port)
        token = findViewById(R.id.token)
        status = findViewById(R.id.status)

        val cfg = Settings.read(this)
        host.setText(cfg.host)
        port.setText(cfg.port.toString())
        token.setText(cfg.token)

        findViewById<Button>(R.id.save).setOnClickListener {
            Settings.write(this, readForm())
            Toast.makeText(this, "Saved", Toast.LENGTH_SHORT).show()
        }

        findViewById<Button>(R.id.start).setOnClickListener {
            val entered = readForm()
            if (entered.host.isBlank() || entered.token.isBlank()) {
                // The host refuses to run on a placeholder (OPEN-7); a
                // device collecting into the void is the same mistake.
                Toast.makeText(
                    this, "Host and token are needed before collecting",
                    Toast.LENGTH_LONG
                ).show()
                return@setOnClickListener
            }
            Settings.write(this, entered)
            startService(Intent(this, CollectorService::class.java))
        }

        findViewById<Button>(R.id.stop).setOnClickListener {
            stopService(Intent(this, CollectorService::class.java))
        }

        requestPermissions()
    }

    override fun onResume() {
        super.onResume()
        status.text = statusText()
    }

    private fun readForm() = UplinkConfig(
        host = host.text.toString().trim(),
        port = port.text.toString().trim().toIntOrNull()
            ?: Settings.DEFAULT_PORT,
        token = token.text.toString().trim(),
        deviceId = Settings.read(this).deviceId,
    )

    private fun statusText(): String {
        val cfg = Settings.read(this)
        val head = if (cfg.host.isBlank()) {
            "Not configured. Set the host and the token, then press Start."
        } else {
            "Target ${cfg.host}:${cfg.port} as ${cfg.deviceId}."
        }
        return head + "\n\n" + lastTrace()
    }

    /**
     * What the app actually did, on screen.
     *
     * The awkward question is always "why did it stop", and the answer is in
     * a file the author cannot reach without a cable.  Showing the tail of
     * that file on the way in means a photograph of this screen carries the
     * whole diagnosis.
     */
    private fun lastTrace(): String {
        val lines = Trace.dump().lines().filter { it.isNotBlank() }
        if (lines.isEmpty()) return "Nothing logged yet."
        return lines.takeLast(14).joinToString("\n")
    }

    private fun requestPermissions() {
        val wanted = mutableListOf(
            Manifest.permission.CAMERA,
            Manifest.permission.RECORD_AUDIO,
        )
        if (Build.VERSION.SDK_INT >= 33) {
            wanted += Manifest.permission.POST_NOTIFICATIONS
        }
        val missing = wanted.filter {
            checkSelfPermission(it) != PackageManager.PERMISSION_GRANTED
        }
        if (missing.isNotEmpty()) {
            requestPermissions(missing.toTypedArray(), PERMISSIONS)
        }
    }

    companion object {
        private const val PERMISSIONS = 1
    }
}
