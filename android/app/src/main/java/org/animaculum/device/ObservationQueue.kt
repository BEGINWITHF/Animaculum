package org.animaculum.device

/**
 * What the phone holds while the host is off.
 *
 * The author's reason for wanting this app at all is that his computer
 * cannot stay on all day, so most of the collecting happens while nothing
 * is listening.  A sense organ that dropped everything it saw in the dark
 * would be a sense organ for one hour a day.
 *
 * Two rules, and the order they are applied in matters.
 *
 * **Drop the oldest.**  A queue that refuses the newest loses the present,
 * which is the one thing a sense organ is for.  So the queue always accepts
 * and always makes room, by pushing out whatever has been waiting longest.
 * The author settled this on 2026-10-29: "丢最旧 + 明确上限".
 *
 * **Cap it.**  A phone holds what it saw until the host can take it, and
 * the host may be off for a day.  Unbounded, that is somebody's storage
 * gone.  The default below is an engineering budget and not a psychological
 * quantity, so it carries no paper - what it does carry is the reason to
 * change it: lower it on a small phone, raise it on one with room.
 *
 * Note what is deliberately absent: anything that decides what is *worth*
 * keeping.  That judgement belongs to the host's salience gate (CAP-7),
 * and a device holding a queue is no more allowed to have an opinion than
 * a device holding a camera is.
 */
data class Observation(
    val contentType: String,
    val body: ByteArray,
    val capturedAtMs: Long,
    val sampleRate: Int? = null,
    val channels: Int? = null,
    // Stable for the life of the item, across retries: the host uses it to
    // tell "the same observation again" from "a new one" (2026-10-31).
    val id: String = java.util.UUID.randomUUID().toString(),
)

class ObservationQueue(val capacityBytes: Long = DEFAULT_CAPACITY_BYTES) {

    private val items = ArrayDeque<Observation>()
    private var bytes = 0L
    private var dropped = 0L

    /** Returns the observation that was pushed out, if any. */
    @Synchronized
    fun add(item: Observation): Observation? {
        items.addLast(item)
        bytes += item.body.size

        var evicted: Observation? = null
        while (bytes > capacityBytes && items.size > 1) {
            val oldest = items.removeFirst()
            bytes -= oldest.body.size
            dropped++
            evicted = oldest
        }
        return evicted
    }

    @Synchronized
    fun take(): Observation? {
        val item = items.removeFirstOrNull() ?: return null
        bytes -= item.body.size
        return item
    }

    @Synchronized
    fun status(): Status = Status(items.size, bytes, dropped)

    data class Status(val queued: Int, val bytes: Long, val dropped: Long)

    companion object {
        // ASSUMPTION (engineering budget, not a psychological quantity):
        // half a gigabyte is a day of collecting at one observation every
        // few seconds without owning the phone.  Change it on the device
        // that has to live with it.
        const val DEFAULT_CAPACITY_BYTES: Long = 512L * 1024 * 1024
    }
}
