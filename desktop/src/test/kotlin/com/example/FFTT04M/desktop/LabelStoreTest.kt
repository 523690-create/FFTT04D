package com.example.FFTT04M.desktop

import com.google.gson.reflect.TypeToken
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class LabelStoreTest {
    @get:Rule val tmp = TemporaryFolder()
    private val type = object : TypeToken<MutableMap<String, String>>() {}.type
    private fun file() = File(tmp.root, "labels.json")
    private fun store() = LabelStore<String>(file(), type)
    private fun LabelStore<String>.put(id: String, v: String) = update { it[id] = v; true }

    @Test fun savesAndReloads() {
        assertTrue(store().put("a", "cough – trockener Husten"))
        assertEquals("cough – trockener Husten", store()["a"])
        assertEquals(listOf("labels.json"), tmp.root.list()!!.toList())   // no .tmp left
    }

    @Test fun truncatedFileIsSetAsideBeforeTheNextSave() {
        val cut = """{"a":"cough","b":"sno"""
        file().writeText(cut)
        assertTrue(store().put("c", "voice"))
        val aside = tmp.root.listFiles()!!.single { ".damaged-" in it.name }
        assertEquals(cut, aside.readText())
        assertEquals("voice", store()["c"])
    }

    @Test fun emptyFileCountsAsDamaged() {
        file().writeText("")
        store()
        assertEquals(1, tmp.root.listFiles()!!.count { ".damaged-" in it.name })
    }

    @Test fun labelsAddedByAnotherWriterSurviveOurSave() {
        file().writeText("""{"a":"cough"}""")
        val app = store()
        store().put("ingested", "snore")
        app.put("b", "voice")
        val now = store()
        assertEquals(listOf("cough", "snore", "voice"), listOf(now["a"], now["ingested"], now["b"]))
    }

    @Test fun unreadableFileRefusesTheChange() {
        file().mkdirs()   // exists but cannot be read as a file
        val s = store()
        assertFalse(s.put("a", "cough"))
        assertNull(s["a"])
    }

    @Test fun nestedMapsRoundTrip() {
        val t = object : TypeToken<MutableMap<String, MutableMap<String, String>>>() {}.type
        LabelStore<MutableMap<String, String>>(file(), t).update { it.getOrPut("clip") { linkedMapOf() }["3"] = "V1"; true }
        assertEquals("V1", LabelStore<MutableMap<String, String>>(file(), t)["clip"]!!["3"])
    }
}
