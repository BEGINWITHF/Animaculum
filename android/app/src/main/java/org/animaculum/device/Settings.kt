package org.animaculum.device

import android.content.Context

/**
 * Where the host is, and the shared token.
 *
 * CAP-8: the address is typed by hand.  No broadcasting, no discovery - a
 * device that can find a host by itself is a device that can be pointed at
 * somebody else's, and OPEN-7 wants the token to be what decides that, not
 * the network.
 *
 * The token is never displayed back once entered and never logged: it is
 * the only thing standing between a stranger on the same wifi and the bot's
 * memory, which is the reason `core/uplink.py` refuses to start on a
 * placeholder and why this app refuses to start a collection without one.
 */
object Settings {

    private const val FILE = "uplink"
    private const val KEY_HOST = "host"
    private const val KEY_PORT = "port"
    private const val KEY_TOKEN = "token"
    private const val KEY_DEVICE = "device"

    const val DEFAULT_PORT = 8765

    fun read(context: Context): UplinkConfig {
        val prefs = context.getSharedPreferences(FILE, Context.MODE_PRIVATE)
        return UplinkConfig(
            host = prefs.getString(KEY_HOST, "") ?: "",
            port = prefs.getInt(KEY_PORT, DEFAULT_PORT),
            token = prefs.getString(KEY_TOKEN, "") ?: "",
            deviceId = prefs.getString(KEY_DEVICE, "") ?: defaultDeviceId(),
        )
    }

    fun write(context: Context, cfg: UplinkConfig) {
        context.getSharedPreferences(FILE, Context.MODE_PRIVATE)
            .edit()
            .putString(KEY_HOST, cfg.host)
            .putInt(KEY_PORT, cfg.port)
            .putString(KEY_TOKEN, cfg.token)
            .putString(KEY_DEVICE, cfg.deviceId)
            .apply()
    }

    /** Enough to tell one phone from another without asking. */
    private fun defaultDeviceId(): String =
        "android-" + android.os.Build.MODEL.replace(Regex("[^A-Za-z0-9-]"), "-")
            .lowercase()
}
