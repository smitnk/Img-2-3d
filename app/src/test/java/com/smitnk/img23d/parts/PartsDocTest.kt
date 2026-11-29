package com.smitnk.img23d.parts

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class PartsDocTest {
    @Test fun addPartTakesFacesAndBecomesCurrent() {
        val d = PartsDoc(10)
        val a = d.addPart(intArrayOf(0, 1, 2))!!
        assertEquals(a.id, d.current)
        val b = d.addPart(intArrayOf(2, 3))!! // steals face 2
        assertEquals(2, d.faceCountOf(a.id)); assertEquals(2, d.faceCountOf(b.id))
        assertEquals(b.id, d.partOfFace(2))
        assertEquals(null, d.addPart(intArrayOf(99, -1))) // out of range = nothing
        assertEquals(2, d.parts.size)
    }

    @Test fun brushAddsAndRemovesAsOneUndoStepPerStroke() {
        val d = PartsDoc(20)
        d.beginStroke()
        assertEquals(3, d.paint(intArrayOf(0, 1, 2), true)) // no current part: a new one starts
        assertEquals(2, d.paint(intArrayOf(3, 4), true))
        d.endStroke()
        assertEquals(1, d.parts.size)
        assertEquals(5, d.faceCountOf(d.current))
        d.beginStroke(); assertEquals(2, d.paint(intArrayOf(0, 1), false)); d.endStroke()
        assertEquals(3, d.faceCountOf(d.current))
        assertTrue(d.undo()) // undoes the erase stroke only
        assertEquals(5, d.faceCountOf(d.current))
        assertTrue(d.undo()) // undoes the whole add stroke (both paint calls)
        assertEquals(0, d.parts.size)
        assertFalse(d.undo())
    }

    @Test fun strokeThatChangesNothingLeavesNoUndoEntry() {
        val d = PartsDoc(5)
        d.addPart(intArrayOf(0, 1))
        d.undo()
        assertFalse(d.canUndo)
        d.addPart(intArrayOf(0, 1))
        d.beginStroke(); assertEquals(0, d.paint(intArrayOf(0, 1), true)); d.endStroke()
        d.beginStroke(); assertEquals(0, d.paint(intArrayOf(3), false)); d.endStroke() // not in the part
        d.undo()
        assertEquals(0, d.parts.size) // the only undo entry was the addPart
    }

    @Test fun brushAddReassignsFacesFromOtherParts() {
        val d = PartsDoc(6)
        val a = d.addPart(intArrayOf(0, 1, 2))!!
        val b = d.addPart(intArrayOf(3, 4))!!
        d.beginStroke(); d.paint(intArrayOf(1, 2), true); d.endStroke() // current = b
        assertEquals(b.id, d.partOfFace(1))
        assertEquals(1, d.faceCountOf(a.id))
        d.beginStroke(); d.paint(intArrayOf(0), true); d.endStroke() // takes a's last face
        assertTrue(d.parts.none { it.id == a.id }) // empty part disappears
    }

    @Test fun mergeDeleteRenameSelect() {
        val d = PartsDoc(8)
        val a = d.addPart(intArrayOf(0, 1))!!
        val b = d.addPart(intArrayOf(2, 3))!!
        val c = d.addPart(intArrayOf(4))!!
        d.rename(a.id, "Head")
        assertTrue(d.merge(a.id, b.id))
        assertEquals(4, d.faceCountOf(a.id)); assertEquals("Head", d.parts.first { it.id == a.id }.name)
        assertFalse(d.merge(a.id, a.id))
        d.select(a.id); assertEquals(a.id, d.current)
        assertTrue(d.delete(c.id))
        assertEquals(PartsDoc.NONE, d.partOfFace(4))
        assertTrue(d.delete(a.id)); assertEquals(PartsDoc.NONE, d.current)
        assertTrue(d.undo()); assertEquals(a.id, d.current) // delete undone, selection restored
        assertEquals(4, d.faceCountOf(a.id))
    }

    @Test fun overlayColoursPartsAndPreview() {
        val d = PartsDoc(5)
        val a = d.addPart(intArrayOf(0, 1))!!
        val o = d.overlay(intArrayOf(3))
        assertEquals(a.color and 0xFFFFFF, o[0] and 0xFFFFFF)
        assertEquals(PartsDoc.CURRENT_ALPHA, o[0] ushr 24)
        assertEquals(0, o[2])
        assertEquals(PartsDoc.PREVIEW_COLOR, o[3])
        d.select(PartsDoc.NONE)
        assertEquals(PartsDoc.PART_ALPHA, d.overlay()[0] ushr 24)
        assertTrue(PartsDoc.colorFor(1) != PartsDoc.colorFor(2))
    }

    @Test fun labelsJsonIsContractShapedWithUniqueSafeNames() {
        val d = PartsDoc(6)
        val a = d.addPart(intArrayOf(0, 1))!!
        val b = d.addPart(intArrayOf(2, 5))!!
        d.addPart(intArrayOf(3))
        d.rename(a.id, "arm/left"); d.rename(b.id, "ARM_left")
        d.delete(d.parts.last().id)
        val j = JSONObject(d.labelsJson())
        val parts = j.getJSONArray("parts")
        assertEquals(2, parts.length())
        assertEquals("arm_left", parts.getJSONObject(0).getString("name"))
        assertEquals("ARM_left 2", parts.getJSONObject(1).getString("name")) // case-insensitive duplicate
        val faces = parts.getJSONObject(1).getJSONArray("faces")
        assertEquals(listOf(2, 5), (0 until faces.length()).map { faces.getInt(it) })
    }

    @Test fun parsesMasksJson() {
        val c = PartsDoc.parseCandidates("""{"candidates":[{"faces":[0,1,9],"score":0.9},{"faces":[],"score":0.5},{"faces":[1,2,3,4],"score":0.7}]}""", 5)
        assertEquals(2, c.size) // empty one dropped, out-of-range face 9 dropped
        assertEquals(listOf(0, 1), c[0].faces.toList())
        assertEquals(listOf("small", "medium", "large"), PartsDoc.candidateLabels(3))
        assertEquals(listOf("small", "large"), PartsDoc.candidateLabels(2))
        assertEquals(0, PartsDoc.parseCandidates("{}", 5).size)
    }
}
