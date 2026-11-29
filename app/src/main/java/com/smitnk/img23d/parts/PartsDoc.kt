package com.smitnk.img23d.parts

import org.json.JSONArray
import org.json.JSONObject

/** One part: [id] is stable for the session, [color] an opaque ARGB used for its swatch and the viewer tint. */
data class Part(val id: Int, val name: String, val color: Int)

/** An AI mask candidate from `prompt` (masks.json), small to large. */
class Candidate(val faces: IntArray, val score: Float)

/**
 * The editable part assignment of one model: every triangle (face index = triangle index in GLB order) belongs to at most one part.
 * Plain Kotlin, no Android, so the editing rules are unit-tested on the JVM. Not thread safe: use it from one thread.
 */
class PartsDoc(val faceCount: Int) {
    private var partOf = IntArray(faceCount) { NONE }
    private var partList = emptyList<Part>()
    private var nextId = 1
    private var nextName = 1
    /** The part the brush edits; [NONE] when nothing is selected. */
    var current = NONE
        private set

    private class Snapshot(val partOf: IntArray, val parts: List<Part>, val current: Int)
    private val undo = ArrayDeque<Snapshot>()
    private var strokeOpen = false

    val parts: List<Part> get() = partList
    val canUndo get() = undo.isNotEmpty()
    fun partOfFace(f: Int) = partOf[f]
    fun faceCountOf(id: Int): Int { var n = 0; for (p in partOf) if (p == id) n++; return n }
    fun counts(): Map<Int, Int> { val m = HashMap<Int, Int>(); for (p in partOf) if (p != NONE) m[p] = (m[p] ?: 0) + 1; return m }

    private fun push() {
        undo.addLast(Snapshot(partOf.copyOf(), partList, current))
        while (undo.size > MAX_UNDO) undo.removeFirst()
    }

    fun undo(): Boolean {
        val s = undo.removeLastOrNull() ?: return false
        partOf = s.partOf; partList = s.parts; current = s.current; strokeOpen = false
        return true
    }

    private fun newPart(name: String? = null): Part {
        val id = nextId++
        return Part(id, name ?: "Part ${nextName++}", colorFor(id))
    }

    /** New part from [faces] (AI candidate); it takes the faces from any other part and becomes the current one. Returns it, or null when empty. */
    fun addPart(faces: IntArray): Part? {
        val valid = faces.filter { it in 0 until faceCount }
        if (valid.isEmpty()) return null
        push()
        val p = newPart()
        partList = partList + p
        for (f in valid) partOf[f] = p.id
        current = p.id
        dropEmpty()
        return p
    }

    /** Starts one brush stroke = one undo step (taken lazily, so a stroke that changes nothing leaves no undo entry). */
    fun beginStroke() { strokeOpen = false }
    fun endStroke() { strokeOpen = false }

    /**
     * Paints [faces] into the current part ([add]) or erases them from it. Adding with no current part starts a new one.
     * @return how many faces changed.
     */
    fun paint(faces: IntArray, add: Boolean): Int {
        if (!add && current == NONE) return 0
        var target = current
        var changed = 0
        for (f in faces) {
            if (f !in 0 until faceCount) continue
            val owner = partOf[f]
            if (add) { if (owner != target || target == NONE) changed++ } else if (owner == target) changed++
        }
        if (changed == 0) return 0
        if (!strokeOpen) { push(); strokeOpen = true }
        if (add && target == NONE) {
            val p = newPart(); partList = partList + p; target = p.id; current = p.id
        }
        for (f in faces) {
            if (f !in 0 until faceCount) continue
            if (add) partOf[f] = target else if (partOf[f] == target) partOf[f] = NONE
        }
        dropEmpty(keep = target)
        return changed
    }

    fun select(id: Int) { if (partList.any { it.id == id } || id == NONE) current = id }

    fun rename(id: Int, name: String) {
        val n = name.take(40)
        partList = partList.map { if (it.id == id) it.copy(name = n) else it }
    }

    /** Merges [b] into [a] (a keeps its name and colour). */
    fun merge(a: Int, b: Int): Boolean {
        if (a == b || partList.none { it.id == a } || partList.none { it.id == b }) return false
        push()
        for (i in partOf.indices) if (partOf[i] == b) partOf[i] = a
        partList = partList.filter { it.id != b }
        if (current == b) current = a
        return true
    }

    fun delete(id: Int): Boolean {
        if (partList.none { it.id == id }) return false
        push()
        for (i in partOf.indices) if (partOf[i] == id) partOf[i] = NONE
        partList = partList.filter { it.id != id }
        if (current == id) current = NONE
        return true
    }

    /** A part whose last face was taken away disappears (except the one being painted, which may be momentarily empty). */
    private fun dropEmpty(keep: Int = NONE) {
        val c = counts()
        val gone = partList.filter { it.id != keep && (c[it.id] ?: 0) == 0 }
        if (gone.isEmpty()) return
        partList = partList - gone.toSet()
        if (gone.any { it.id == current }) current = NONE
    }

    /**
     * Per-face ARGB for the viewer overlay: a part's colour at [PART_ALPHA] (stronger for the current part), the [preview] faces (an AI
     * candidate not yet added) in [PREVIEW_COLOR], 0 elsewhere.
     */
    fun overlay(preview: IntArray? = null): IntArray {
        val colorOf = HashMap<Int, Int>()
        for (p in partList) colorOf[p.id] = withAlpha(p.color, if (p.id == current) CURRENT_ALPHA else PART_ALPHA)
        val out = IntArray(faceCount)
        for (f in 0 until faceCount) { val o = partOf[f]; if (o != NONE) out[f] = colorOf[o] ?: 0 }
        if (preview != null) for (f in preview) if (f in 0 until faceCount) out[f] = PREVIEW_COLOR
        return out
    }

    /** labels.json for `split`: {"parts":[{"name":..., "faces":[...]}]}. Names are made unique and file-name safe. */
    fun labelsJson(): String {
        val byPart = HashMap<Int, ArrayList<Int>>()
        for (f in 0 until faceCount) { val o = partOf[f]; if (o != NONE) byPart.getOrPut(o) { ArrayList() }.add(f) }
        val used = HashSet<String>()
        val sb = StringBuilder("{\"parts\":[")
        var first = true
        for (p in partList) {
            val faces = byPart[p.id] ?: continue
            if (!first) sb.append(',')
            first = false
            var name = safeName(p.name).ifBlank { "part" }
            var n = 2
            val base = name
            while (!used.add(name.lowercase())) name = "$base ${n++}"
            sb.append("{\"name\":").append(JSONObject.quote(name)).append(",\"faces\":[")
            for (i in faces.indices) { if (i > 0) sb.append(','); sb.append(faces[i]) }
            sb.append("]}")
        }
        return sb.append("]}").toString()
    }

    companion object {
        const val NONE = -1
        const val MAX_UNDO = 12
        const val PART_ALPHA = 0xA0
        const val CURRENT_ALPHA = 0xD0
        const val PREVIEW_COLOR = (0xD8 shl 24) or 0xFFE066

        /** Golden-angle hue steps give neighbouring parts clearly different colours. */
        fun colorFor(id: Int): Int {
            val h = (id * 137.508f) % 360f / 60f
            val v = 0.95f; val sat = 0.65f
            val c = v * sat; val x = c * (1f - kotlin.math.abs(h % 2f - 1f)); val m = v - c
            val (r, g, b) = when (h.toInt()) { 0 -> Triple(c, x, 0f); 1 -> Triple(x, c, 0f); 2 -> Triple(0f, c, x); 3 -> Triple(0f, x, c); 4 -> Triple(x, 0f, c); else -> Triple(c, 0f, x) }
            fun ch(f: Float) = ((f + m) * 255f + 0.5f).toInt().coerceIn(0, 255)
            return (0xFF shl 24) or (ch(r) shl 16) or (ch(g) shl 8) or ch(b)
        }

        private fun withAlpha(c: Int, a: Int) = (a shl 24) or (c and 0xFFFFFF)

        fun safeName(s: String) = s.trim().replace(Regex("""[\\/:*?"<>|\u0000-\u001f]"""), "_").take(40)

        /** masks.json -> candidates (small to large as the script wrote them), faces out of range dropped. */
        fun parseCandidates(json: String, faceCount: Int): List<Candidate> {
            val arr = JSONObject(json).optJSONArray("candidates") ?: JSONArray()
            return (0 until arr.length()).mapNotNull { i ->
                val o = arr.optJSONObject(i) ?: return@mapNotNull null
                val fa = o.optJSONArray("faces") ?: return@mapNotNull null
                val faces = (0 until fa.length()).map { fa.getInt(it) }.filter { it in 0 until faceCount }.toIntArray()
                if (faces.isEmpty()) null else Candidate(faces, o.optDouble("score", 0.0).toFloat())
            }.take(3)
        }

        /** Chip labels for [n] candidates: small / medium / large. */
        fun candidateLabels(n: Int) = when (n) { 1 -> listOf("part"); 2 -> listOf("small", "large"); else -> listOf("small", "medium", "large") }.take(n)
    }
}
