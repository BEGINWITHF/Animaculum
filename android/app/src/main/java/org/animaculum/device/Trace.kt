package org.animaculum.device

import android.content.Context
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * What the app did, kept on disk because the interesting crashes are the
 * ones that kill the process.
 *
 * An in-memory log is useless here: the question is always "why did it
 * stop", and by the time anybody reads it the process that could answer is
 * gone.  So every line is appended to a file in the app's own storage,
 * which survives the process and needs no permission.
 *
 * This is a device-side *diagnostic*, not perception.  It records what the
 * service did - started, camera opened, session failed, upload succeeded -
 * and never anything about what was in front of the camera (CAP-7).
 */
object Trace {

    private const val MAX_LINES = 60
    private const val MAX_BYTES = 64 * 1024

    private val lines = ArrayDeque<String>()
    private val stamp = SimpleDateFormat("MM-dd HH:mm:ss", Locale.US)
    private var file: File? = null

    fun init(context: Context) {
        if (file == null) file = File(context.filesDir, "trace.txt")
    }

    @Synchronized
    fun note(what: String) {
        val line = "${stamp.format(Date())}  $what"
        lines.addLast(line)
        while (lines.size > MAX_LINES) lines.removeFirst()

        val target = file ?: return
        runCatching {
            if (target.exists() && target.length() > MAX_BYTES) target.delete()
            target.appendText(line + "\n")
        }
    }

    @Synchronized
    fun dump(): String {
        val memory = lines.joinToString("\n")
        val onDisk = runCatching { file?.readText() }.getOrNull()
        return if (onDisk.isNullOrBlank()) memory else onDisk.trimEnd()
    }

    @Synchronized
    fun clear() {
        lines.clear()
        runCatching { file?.delete() }
    }
}
