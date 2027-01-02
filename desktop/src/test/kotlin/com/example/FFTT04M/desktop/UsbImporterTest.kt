package com.example.FFTT04M.desktop

import org.junit.Assert.*
import org.junit.Test
import java.io.File

class UsbImporterTest {
    private val pub = "/sdcard/Documents/FFTT04M"
    private val privL = "/sdcard/Android/data/com.example.FFTT04L/files"
    private fun offer(dir: String, ms: Long) = UsbImporter.Offer("phone", "app", 1, ms, listOf("a"), dir)

    @Test fun anOldOfferInAnotherFolderDoesNotHideTheLatest() {
        assertEquals(privL, UsbImporter.latestOffer(listOf(offer(pub, 100), offer(privL, 200)))!!.dir)
        assertNull(UsbImporter.latestOffer(emptyList()))
    }

    @Test fun onlyOfferedClipsAreCountedAndNoOfferMeansNoAck() {
        val pulled = listOf(File("x/FFTT04M/a.wav"), File("x/FFTT04M/old1.wav"), File("x/FFTT04M/old2.wav"))
        val two = UsbImporter.Offer("phone", "app", 2, 1, listOf("a", "b"))
        assertEquals(1, UsbImporter.receivedCount(two, pulled))
        assertNull(UsbImporter.receivedCount(null, pulled))
        assertNull(UsbImporter.receivedCount(two.copy(recordings = emptyList()), pulled))
    }

    @Test fun theOfferedFolderIsPulledFirst() {
        assertEquals(privL, UsbImporter.pullOrder(privL).first())
        assertEquals(3, UsbImporter.pullOrder(privL).size)
    }

    @Test fun withoutAnOfferThePublicFolderComesFirst() {
        assertEquals(pub, UsbImporter.pullOrder(null).first())
        assertTrue(privL in UsbImporter.pullOrder(null))
    }
}
