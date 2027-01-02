package com.example.FFTT04M.desktop

import com.google.gson.JsonParser
import java.io.File

/**
 * Pulls cough recordings + their per-recording metadata sidecars off a USB-connected Android device
 * (FFTT04L or FFTT04M: separate appIds, one shared public folder) via adb, into a local
 * folder the analyzer can load. Mirrors the device-side "USB Upload" item added to the SHARE dialog.
 */
object UsbImporter {

    // Where the apps keep recordings: public Documents/FFTT04M first (survives uninstall), then the
    // app-private external dir of each app as a fallback.
    private const val PUBLIC_DIR = "/sdcard/Documents/FFTT04M"
    private val REMOTE_DIRS = listOf(
        PUBLIC_DIR,
        "/sdcard/Android/data/com.example.FFTT04M/files",
        "/sdcard/Android/data/com.example.FFTT04L/files",
    )
    // Cooperative-handshake manifests exchanged in the public folder.
    private const val OFFER_NAME = "fftt_usb_offer.json"
    private const val ACK_NAME = "fftt_usb_ack.json"

    data class Device(val serial: String, val model: String)
    data class PullResult(
        val ok: Boolean, val wavCount: Int, val dir: File, val message: String,
        val files: List<File> = emptyList(), val srcDir: String = "", val totalBytes: Long = 0L,
    )

    /** Human-readable byte size (e.g. "3.4 MB") for transfer logs. */
    fun humanBytes(n: Long): String {
        if (n < 1024) return "$n B"
        val units = arrayOf("KB", "MB", "GB", "TB")
        var v = n.toDouble() / 1024; var i = 0
        while (v >= 1024 && i < units.size - 1) { v /= 1024; i++ }
        return String.format("%.1f %s", v, units[i])
    }
    /** An active offer the phone published via SHARE → "Offer recordings to desktop". */
    data class Offer(val deviceModel: String, val app: String, val count: Int, val createdMs: Long,
                     val recordings: List<String> = emptyList(),
                     /** Folder on the phone the offer was published in: the offered clips and the ack belong there. */
                     val dir: String = PUBLIC_DIR)

    /** Offers are never withdrawn, so an old one can sit in another folder: the latest one counts. */
    internal fun latestOffer(offers: List<Offer>): Offer? = offers.maxByOrNull { it.createdMs }

    /** How many of the offered clips are now on the desktop, or null when that can't be known (no readable
     *  offer, or one without names). Then no ack may be sent: the import folder accumulates across sessions,
     *  and a phone that reads its total as "all received" deletes clips that never arrived. */
    internal fun receivedCount(offer: Offer?, pulled: List<File>): Int? {
        if (offer == null || offer.recordings.isEmpty()) return null
        val bases = pulled.mapTo(HashSet()) { it.nameWithoutExtension }
        return offer.recordings.count { it in bases }
    }

    /** Folders to try, the offered one first. Otherwise old clips in the public folder would be pulled
     *  instead of the ones an app without public-storage access is offering. */
    internal fun pullOrder(offeredDir: String?): List<String> = (listOfNotNull(offeredDir) + REMOTE_DIRS).distinct()

    // ---- adb resolution (PATH, then the standard Android SDK location) --------------------------
    @Volatile private var adbCached: String? = null
    private fun adb(): String? {
        adbCached?.let { return it }
        val candidates = buildList {
            (System.getenv("ANDROID_HOME") ?: System.getenv("ANDROID_SDK_ROOT"))?.let {
                add(File(it, "platform-tools/adb.exe").absolutePath)
            }
            System.getenv("LOCALAPPDATA")?.let {
                add(File(it, "Android\\Sdk\\platform-tools\\adb.exe").absolutePath)
            }
            add("adb")
        }
        adbCached = candidates.firstOrNull { canRun(it) }
        return adbCached
    }

    fun adbAvailable(): Boolean = adb() != null

    private fun canRun(exe: String): Boolean = try {
        val p = ProcessBuilder(exe, "version").redirectErrorStream(true).start()
        p.inputStream.readBytes(); p.waitFor(); p.exitValue() == 0
    } catch (e: Exception) { false }

    private fun run(vararg args: String): Pair<Int, String> {
        val exe = adb() ?: return -1 to "adb not found"
        return try {
            val p = ProcessBuilder(listOf(exe) + args).redirectErrorStream(true).start()
            val out = p.inputStream.readBytes().toString(Charsets.UTF_8)
            p.waitFor()
            p.exitValue() to out
        } catch (e: Exception) { -1 to (e.message ?: "adb error") }
    }

    /** Connected, authorized devices (`adb devices -l`). */
    fun listDevices(): List<Device> {
        val (_, out) = run("devices", "-l")
        return out.lineSequence().drop(1).mapNotNull { line ->
            val t = line.trim()
            if (t.isEmpty() || !t.contains("device")) return@mapNotNull null
            val cols = t.split(Regex("\\s+"))
            if (cols.size < 2 || cols[1] != "device") return@mapNotNull null
            val model = Regex("model:(\\S+)").find(t)?.groupValues?.get(1) ?: "device"
            Device(cols[0], model)
        }.toList()
    }

    /** Pull all recordings from [device] into <importRoot>/<serial>/, trying [offeredDir] then each known remote dir. */
    fun pull(device: Device, importRoot: File, offeredDir: String? = null): PullResult {
        val dest = File(importRoot, device.serial).apply { mkdirs() }
        var pulledFrom: String? = null
        for (remote in pullOrder(offeredDir)) {
            // Does the remote dir exist and hold any .wav?
            val (_, ls) = run("-s", device.serial, "shell", "ls", "$remote/*.wav")
            if (ls.contains("No such file", true) || ls.contains("not found", true) || ls.isBlank()) continue
            val (code, out) = run("-s", device.serial, "pull", "-a", remote, dest.absolutePath)
            if (code == 0) { pulledFrom = remote; break }
            else if (out.isNotBlank() && !out.contains("No such file", true)) {
                return PullResult(false, 0, dest, "adb pull failed: ${out.trim().take(200)}")
            }
        }
        if (pulledFrom == null) {
            return PullResult(false, 0, dest,
                "No recordings found on ${device.model}. Run SHARE → 'USB Upload (to desktop)' on the device first.")
        }
        val wavFiles = dest.walkTopDown().filter { it.isFile && it.extension.equals("wav", true) }.toList()
        val bytes = wavFiles.sumOf { it.length() }
        return PullResult(true, wavFiles.size, dest,
            "Pulled ${wavFiles.size} recording(s) (${humanBytes(bytes)}) from ${device.model} ($pulledFrom)",
            files = wavFiles, srcDir = pulledFrom, totalBytes = bytes)
    }

    // ---- Cooperative handshake -----------------------------------------------------------------

    /** Read the device's published offer manifest (null if none / not currently offering). */
    fun readOffer(device: Device): Offer? {
        val tmp = File.createTempFile("fftt_offer", ".json")
        try {
            return latestOffer(REMOTE_DIRS.mapNotNull { readOfferIn(device, it, tmp) })
        } finally {
            tmp.delete()
        }
    }

    private fun readOfferIn(device: Device, remote: String, tmp: File): Offer? {
        try {
            tmp.writeText("")
            val (code, _) = run("-s", device.serial, "pull", "$remote/$OFFER_NAME", tmp.absolutePath)
            if (code != 0 || !tmp.isFile || tmp.length() == 0L) return null
            val o = JsonParser.parseString(tmp.readText()).asJsonObject
            if (o.get("status")?.asString != "offering") return null
            val recs = o.getAsJsonArray("recordings")?.mapNotNull { it.asString } ?: emptyList()
            return Offer(
                deviceModel = o.get("device_model")?.asString ?: device.model,
                app = o.get("app")?.asString ?: "FFTT04",
                count = o.get("count")?.asInt ?: 0,
                createdMs = o.get("created_ms")?.asLong ?: 0L,
                recordings = recs,
                dir = remote,
            )
        } catch (e: Exception) { return null }
    }

    /** Acknowledge receipt back to the phone ([remoteDir] = beside the offer it published) so its dialog confirms. */
    fun sendAck(device: Device, receivedCount: Int, remoteDir: String): Boolean {
        val tmp = File.createTempFile("fftt_ack", ".json")
        return try {
            tmp.writeText(
                "{\"type\":\"fftt_usb_ack\",\"status\":\"received\"," +
                "\"received_count\":$receivedCount," +
                "\"received_ms\":${System.currentTimeMillis()},\"by\":\"FFTT04D desktop\"}"
            )
            val (code, _) = run("-s", device.serial, "push", tmp.absolutePath, "$remoteDir/$ACK_NAME")
            code == 0
        } catch (e: Exception) {
            false
        } finally {
            tmp.delete()
        }
    }
}
