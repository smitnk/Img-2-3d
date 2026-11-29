package com.smitnk.img23d.parts

import com.smitnk.img23d.blender.BlenderRunner
import com.smitnk.img23d.data.Model
import com.smitnk.img23d.viewer.GltfMesh
import com.smitnk.img23d.viewer.MeshPicker
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.Locale

enum class EditMode(val label: String) { TAP_AI("Tap AI"), BRUSH_ADD("Brush add"), BRUSH_REMOVE("Brush remove") }

sealed interface PartsPhase {
    data object Loading : PartsPhase
    /** First open of a model: the AI encodes it once (cached in the model folder). [total] = 0 until the script reports steps. */
    data class Encoding(val step: Int, val total: Int, val text: String) : PartsPhase
    data object Ready : PartsPhase
    data class Failed(val message: String) : PartsPhase
}

data class PartRow(val id: Int, val name: String, val color: Int, val faces: Int)
data class CandidateRow(val label: String, val faces: Int)

data class PartsUi(
    val modelId: String = "",
    val phase: PartsPhase = PartsPhase.Loading,
    val mode: EditMode = EditMode.TAP_AI,
    /** Brush radius in dp. */
    val brushDp: Float = 28f,
    val parts: List<PartRow> = emptyList(),
    val current: Int = PartsDoc.NONE,
    val candidates: List<CandidateRow> = emptyList(),
    val candidate: Int = 0,
    val prompting: Boolean = false,
    val canUndo: Boolean = false,
    /** Short non-fatal message (a failed prompt, "select a part first"). */
    val notice: String? = null,
    val faceCount: Int = 0,
)

/**
 * State and AI calls of the "Select parts (tap)" editor. One session at a time (the model being edited). The heavy objects (mesh, BVH,
 * assignment) live here so they survive leaving to the Running screen for the split and coming back; [close] frees them.
 * Everything that touches [doc] runs on [scope]'s (main) thread; Blender runs through [runner]'s one-job lock.
 */
class PartsController(
    private val scope: CoroutineScope,
    private val runner: BlenderRunner,
    private val threads: () -> Int,
    private val isBusy: () -> Boolean,
    private val totalRamBytes: () -> Long,
) {
    private val _ui = MutableStateFlow(PartsUi())
    val ui: StateFlow<PartsUi> = _ui.asStateFlow()

    var mesh: GltfMesh? = null; private set
    var picker: MeshPicker? = null; private set
    var doc: PartsDoc? = null; private set
    private var candidates: List<Candidate> = emptyList()
    private var cacheDir: File? = null
    private var glb: File? = null
    private var work: Job? = null
    private var inStroke = false
    /** The screen's viewer: set while the editor is on screen; gets the per-face colours on every change. */
    var overlaySink: ((IntArray) -> Unit)? = null
        set(v) { field = v; if (v != null) doc?.let { v(it.overlay(preview())) } }

    fun isOpen(modelId: String) = _ui.value.modelId == modelId

    /** Opens (or keeps) the session for [m]; encodes on first use. */
    fun open(m: Model) {
        if (isOpen(m.id) && _ui.value.phase !is PartsPhase.Failed) return
        close()
        cacheDir = File(m.dir, CACHE); glb = m.glb
        _ui.value = PartsUi(modelId = m.id)
        work = scope.launch {
            try {
                val g = withContext(Dispatchers.Default) { GltfMesh(m.glb.readBytes()) }
                val pk = withContext(Dispatchers.Default) { MeshPicker(g.positions, g.indices) }
                mesh = g; picker = pk; doc = PartsDoc(pk.faceCount)
                _ui.update { it.copy(faceCount = pk.faceCount) }
                if (cacheReady()) { _ui.update { it.copy(phase = PartsPhase.Ready) }; publish() } else encode()
            } catch (e: CancellationException) { throw e
            } catch (e: Throwable) { _ui.update { it.copy(phase = PartsPhase.Failed(e.message ?: e.toString())) } }
        }
    }

    fun retry() { val id = _ui.value.modelId; if (id.isNotEmpty() && doc != null) { work?.cancel(); work = scope.launch { encode() } } }

    fun close() {
        if (work?.isActive == true) { work?.cancel(); runner.cancel() }
        work = null; mesh = null; picker = null; doc = null; candidates = emptyList(); inStroke = false
        _ui.value = PartsUi()
    }

    private fun cacheReady(): Boolean {
        val d = cacheDir ?: return false
        return File(d, ".done").isFile && listOf("meta.json", "feat.npy", "points.npy", "face_map.npy").all { File(d, it).isFile }
    }

    private suspend fun encode() {
        val dir = cacheDir ?: return
        val g = glb ?: return
        if (isBusy()) { _ui.update { it.copy(phase = PartsPhase.Failed("Another job is still running. Try again when it has finished.")) }; return }
        if (totalRamBytes() < 5_000_000_000L) {
            _ui.update { it.copy(phase = PartsPhase.Failed("Select parts needs about 1 GB of free memory, so a phone with at least 6 GB RAM.")) }; return
        }
        _ui.update { it.copy(phase = PartsPhase.Encoding(0, 0, "Starting the AI")) }
        try {
            dir.deleteRecursively(); dir.mkdirs()
            withContext(Dispatchers.IO) { g.copyTo(File(runner.jobIn.apply { mkdirs() }, "input.glb"), overwrite = true) }
            runner.runRaw("p3sam_interactive.py",
                listOf("encode", "--mesh", "/opt/job/input.glb", "--cache", GUEST_CACHE, "--models", GUEST_MODELS, "--threads", threadArg().toString()),
                threadArg(), listOf(dir to GUEST_CACHE), false) { l ->
                STEP.find(l)?.let { r ->
                    val i = r.groupValues[1].toInt(); val n = r.groupValues[2].toInt()
                    _ui.update { it.copy(phase = PartsPhase.Encoding(i, n, "Reading the model: step $i of $n")) }
                }
            }
            if (!cacheReady0(dir)) throw IllegalStateException("The AI did not write its cache (meta.json, feat.npy, points.npy, face_map.npy).")
            File(dir, ".done").writeText("1")
            _ui.update { it.copy(phase = PartsPhase.Ready) }
            publish()
        } catch (e: CancellationException) { throw e
        } catch (e: Throwable) {
            dir.deleteRecursively()
            _ui.update { it.copy(phase = PartsPhase.Failed(e.message ?: e.toString())) }
        }
    }

    private fun cacheReady0(d: File) = listOf("meta.json", "feat.npy", "points.npy", "face_map.npy").all { File(d, it).isFile }
    private fun threadArg() = threads().takeIf { it > 0 } ?: 4

    // ---------- viewer events ----------
    fun setMode(m: EditMode) { endStroke(); _ui.update { it.copy(mode = m, notice = null) } }
    fun setBrushDp(v: Float) = _ui.update { it.copy(brushDp = v) }
    fun dismissNotice() = _ui.update { it.copy(notice = null) }

    /** A tap on the model (null = background). In Tap AI mode runs the AI on that triangle. */
    fun tap(hit: MeshPicker.Hit?) {
        val st = _ui.value
        if (st.phase != PartsPhase.Ready || st.mode != EditMode.TAP_AI) return
        if (hit == null) { clearCandidates(); return }
        if (st.prompting) return
        val dir = cacheDir ?: return
        clearCandidates()
        _ui.update { it.copy(prompting = true, notice = null) }
        work = scope.launch {
            try {
                File(dir, "masks.json").delete()
                runner.runRaw("p3sam_interactive.py",
                    listOf("prompt", "--cache", GUEST_CACHE, "--models", GUEST_MODELS, "--point", "%.6f,%.6f,%.6f".format(Locale.US, hit.x, hit.y, hit.z), "--face", hit.face.toString()),
                    threadArg(), listOf(dir to GUEST_CACHE), false) { }
                val f = File(dir, "masks.json")
                val found = withContext(Dispatchers.IO) { if (f.isFile) PartsDoc.parseCandidates(f.readText(), doc?.faceCount ?: 0) else emptyList() }
                if (found.isEmpty()) _ui.update { it.copy(prompting = false, notice = "The AI found no part there. Tap somewhere else.") }
                else {
                    candidates = found
                    val labels = PartsDoc.candidateLabels(found.size)
                    val pick = if (found.size >= 2) 1 else 0 // medium by default
                    _ui.update { it.copy(prompting = false, candidates = found.mapIndexed { i, c -> CandidateRow(labels[i], c.faces.size) }, candidate = pick) }
                    publish()
                }
            } catch (e: CancellationException) { throw e
            } catch (e: Throwable) { _ui.update { it.copy(prompting = false, notice = "AI failed: ${e.message?.lineSequence()?.lastOrNull { it.isNotBlank() } ?: e}") } }
        }
    }

    fun chooseCandidate(i: Int) { if (i in candidates.indices) { _ui.update { it.copy(candidate = i) }; publish() } }

    fun clearCandidates() {
        if (candidates.isEmpty()) return
        candidates = emptyList()
        _ui.update { it.copy(candidates = emptyList(), candidate = 0) }
        publish()
    }

    fun addCandidate() {
        val d = doc ?: return
        val c = candidates.getOrNull(_ui.value.candidate) ?: return
        d.addPart(c.faces)
        candidates = emptyList()
        _ui.update { it.copy(candidates = emptyList(), candidate = 0) }
        publish()
    }

    /** One brush sample: the triangles under the finger. */
    fun brush(faces: IntArray) {
        val d = doc ?: return
        val st = _ui.value
        if (st.mode == EditMode.TAP_AI) return
        val add = st.mode == EditMode.BRUSH_ADD
        if (!add && d.current == PartsDoc.NONE) { _ui.update { it.copy(notice = "Select a part in the list first, then erase from it.") }; return }
        if (!inStroke) { d.beginStroke(); inStroke = true }
        if (d.paint(faces, add) > 0) publish()
    }

    fun endStroke() { if (inStroke) { doc?.endStroke(); inStroke = false } }

    // ---------- parts list ----------
    fun select(id: Int) { doc?.select(if (doc?.current == id) PartsDoc.NONE else id); publish() }
    fun rename(id: Int, name: String) { doc?.rename(id, name); publish() }
    fun delete(id: Int) { doc?.delete(id); publish() }
    fun merge(a: Int, b: Int) { doc?.merge(a, b); publish() }
    fun undo() { endStroke(); doc?.undo(); publish() }

    /** labels.json text for the split, or null when no part has any face. */
    fun labelsJson(): String? = doc?.takeIf { d -> d.parts.any { d.faceCountOf(it.id) > 0 } }?.labelsJson()

    private fun preview() = candidates.getOrNull(_ui.value.candidate)?.faces

    private fun publish() {
        val d = doc ?: return
        val counts = d.counts()
        val rows = d.parts.map { PartRow(it.id, it.name, it.color, counts[it.id] ?: 0) }
        _ui.update { it.copy(parts = rows, current = d.current, canUndo = d.canUndo) }
        overlaySink?.invoke(d.overlay(preview()))
    }

    private companion object {
        const val CACHE = "p3cache"
        const val GUEST_CACHE = "/opt/p3cache"
        const val GUEST_MODELS = "/opt/p3sam"
        val STEP = Regex("""\[step (\d+)/(\d+)]""")
    }
}
