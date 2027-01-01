package com.example.FFTT04M.desktop

import com.google.gson.Gson
import java.io.File
import java.io.IOException
import java.lang.reflect.Type
import java.nio.file.Files
import java.nio.file.StandardCopyOption

/**
 * One JSON file of hand-made labels (id → value), held in memory. These files live outside git, so a lost
 * one cannot be recovered. Hence:
 *  - a save writes `<name>.tmp` and renames it, so a crash mid-save leaves the previous file whole;
 *  - a file that does not parse is copied to `<name>.damaged-<time>` before anything can overwrite it;
 *  - each change is applied on top of what is on disk NOW, so labels another writer added since we loaded
 *    (`:desktop:ingestClips`, a second app window) are kept;
 *  - if the file cannot be read or set aside, the change is refused rather than saved over it.
 */
class LabelStore<V : Any>(private val file: File, private val type: Type) {
    private val gson = Gson()
    private var map: MutableMap<String, V> = linkedMapOf()
    private var seen: Pair<Long, Long>? = null   // (mtime, length) of the file `map` came from

    init { refresh() }

    @Synchronized operator fun get(id: String): V? = map[id]
    val size: Int @Synchronized get() = map.size

    /** Run [change] on the current map and save if it returns true. False = not saved (reason on stderr). */
    @Synchronized fun update(change: (MutableMap<String, V>) -> Boolean): Boolean {
        if (!refresh()) { System.err.println("${file.name}: change NOT applied, the existing file is unreadable"); return false }
        if (!change(map)) return true
        return try { save(); true }
        catch (e: Exception) { System.err.println("${file.name} save failed: $e"); false }
    }

    /** Reload if the file changed on disk. False = there is a file whose content is neither loaded nor set aside. */
    private fun refresh(): Boolean {
        if (!file.exists()) return true
        val stamp = file.lastModified() to file.length()
        if (stamp == seen) return true
        val text = try { file.readText() }
            catch (e: IOException) { System.err.println("${file.name} read failed: $e"); return false }
        val parsed: MutableMap<String, V>? = try { gson.fromJson(text, type) } catch (e: RuntimeException) { null }
        if (parsed != null) map = parsed
        else {
            val aside = File(file.parentFile, "${file.name}.damaged-${System.currentTimeMillis()}")
            try { Files.copy(file.toPath(), aside.toPath()) }
            catch (e: IOException) { System.err.println("${file.name} is damaged and could not be set aside: $e"); return false }
            System.err.println("${file.name} is damaged; copied to ${aside.name}")
        }
        seen = stamp
        return true
    }

    private fun save() {
        file.absoluteFile.parentFile.mkdirs()
        val tmp = File(file.absoluteFile.parentFile, "${file.name}.tmp")
        try {
            tmp.writeText(gson.toJson(map, type))
            Files.move(tmp.toPath(), file.toPath(), StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
        } finally { tmp.delete() }   // no-op after a successful move
        seen = file.lastModified() to file.length()
    }
}
