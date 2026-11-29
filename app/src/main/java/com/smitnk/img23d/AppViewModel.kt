package com.smitnk.img23d

import android.app.Application
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Build
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.smitnk.img23d.ai.ScriptWriter
import com.smitnk.img23d.blender.BlenderException
import com.smitnk.img23d.blender.BlenderResult
import com.smitnk.img23d.blender.BlenderRunner
import com.smitnk.img23d.blender.BlenderRuntime
import com.smitnk.img23d.blender.BuilderSpec
import com.smitnk.img23d.body.BodyMorph
import com.smitnk.img23d.body.BodyPack
import com.smitnk.img23d.body.TexPack
import com.smitnk.img23d.body.EsrganPack
import com.smitnk.img23d.ai.PhotoEnhancer
import com.smitnk.img23d.body.CurioPack
import com.smitnk.img23d.body.HunyuanPaintPack
import com.smitnk.img23d.body.P3samPack
import com.smitnk.img23d.parts.PartsController
import com.smitnk.img23d.body.UnirigPack
import com.smitnk.img23d.body.HunyuanMvPack
import com.smitnk.img23d.body.HunyuanPack
import com.smitnk.img23d.core.HunyuanShape
import com.smitnk.img23d.core.TextureDiffusion
import com.smitnk.img23d.body.BodySpec
import com.smitnk.img23d.body.PackStatus
import com.smitnk.img23d.viewer.GltfMesh
import com.smitnk.img23d.repair.MeshRepair
import kotlinx.coroutines.ensureActive
import kotlin.coroutines.coroutineContext
import com.smitnk.img23d.blender.ExportPreset
import com.smitnk.img23d.blender.MemoryProbe
import com.smitnk.img23d.blender.Preset
import com.smitnk.img23d.blender.RuntimeStatus
import com.smitnk.img23d.blender.ScriptAssets
import com.smitnk.img23d.core.TripoSR
import com.smitnk.img23d.data.Library
import com.smitnk.img23d.data.Model
import com.smitnk.img23d.data.ModelManager
import com.smitnk.img23d.data.ModelStatus
import com.smitnk.img23d.data.Settings
import com.smitnk.img23d.data.SettingsStore
import com.smitnk.img23d.data.Source
import com.smitnk.img23d.data.verifyLocal
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File
import java.io.OutputStream

enum class PhotoMode { MESH, CHARACTER }

sealed interface Dest {
    data object Home : Dest
    data object Library : Dest
    data object Settings : Dest
    data class Photo(val mode: PhotoMode) : Dest
    data object Builder : Dest
    data object Script : Dest
    data object Text : Dest
    data object Presets : Dest
    data object Body : Dest
    data class PresetConfig(val preset: Preset) : Dest
    data object Running : Dest
    data class Result(val id: String) : Dest
    /** Select parts (tap): the interactive Auto Split editor for one model. */
    data class Parts(val id: String) : Dest
}

data class RunState(
    val title: String = "",
    val engine: String = "",
    val stage: String = "",
    val fraction: Float? = null,
    val step: Int = 1,
    val steps: Int = 1,
    val lines: List<String> = emptyList(),
    val elapsedMs: Long = 0,
    val memMb: Int = 0,
    val peakMb: Int = 0,
)

data class ScriptState(val fileName: String = "", val code: String = "", val params: String = "{}")

data class TextState(
    val description: String = "",
    val style: String = "Stylized cartoon",
    val detail: String = "medium",
    val draft: ScriptWriter.Draft? = null,
    val writing: Boolean = false,
    val lastLog: String = "",
)

data class Failure(val title: String, val message: String, val canRepair: Boolean = false)

data class UiState(
    val stack: List<Dest> = listOf(Dest.Home),
    val modelStatus: ModelStatus = ModelStatus.Checking,
    val runtime: RuntimeStatus = RuntimeStatus.NotInstalled,
    val image: Bitmap? = null,
    val views: Map<Int, Bitmap> = emptyMap(), // Hunyuan3D-2mv extra views: 1 left, 2 back, 3 right
    val builder: BuilderSpec = BuilderSpec(),
    val presetName: String = "",
    val presetColors: Map<String, String> = emptyMap(),
    val script: ScriptState = ScriptState(),
    val text: TextState = TextState(),
    val run: RunState = RunState(),
    val models: List<Model> = emptyList(),
    val filter: Source? = null,
    val query: String = "",
    val failure: Failure? = null,
    val storageMb: Long = 0,
    /** Preset export in progress (its label), and a finished one waiting for a save location (file, model name). */
    val exporting: String? = null,
    val exportReady: Pair<File, String>? = null,
    /** Builder live preview: the last quick build (no rig, no postprocess) and whether one is running. */
    val builderPreview: File? = null,
    val builderPreviewBusy: Boolean = false,
    val builderPreviewVersion: Int = 0,
    val body: BodySpec = BodySpec(),
    val bodyPack: PackStatus = PackStatus.NotInstalled,
    val texPack: PackStatus = PackStatus.NotInstalled,
    val esrganPack: PackStatus = PackStatus.NotInstalled,
    val hunyuanPack: PackStatus = PackStatus.NotInstalled,
    val hunyuanMvPack: PackStatus = PackStatus.NotInstalled,
    val unirigPack: PackStatus = PackStatus.NotInstalled,
    val hunyuanPaintPack: PackStatus = PackStatus.NotInstalled,
    val p3samPack: PackStatus = PackStatus.NotInstalled,
    /** Backup / restore of packs to a user folder: progress text, or null when idle. */
    val packFolder: String? = null,
    /** Live morph of [body] (no Blender), rebuilt on every edit. */
    val bodyPreview: GltfMesh? = null,
) {
    val dest: Dest get() = stack.last()
    val visibleModels get() = models.filter { (filter == null || it.source == filter) && (query.isBlank() || it.name.contains(query, true)) }
}

class AppViewModel(app: Application) : AndroidViewModel(app) {
    val models = ModelManager(app)
    val runtime = BlenderRuntime(app)
    private val runner = BlenderRunner(app, runtime)
    private val library = Library(app)
    private val settingsStore = SettingsStore(app)
    val settings: StateFlow<Settings> = settingsStore.state
    private val writer by lazy { ScriptWriter(ScriptAssets.read(app, "SCRIPT_CONTRACT.md"), ScriptAssets.read(app, "examples/robot.py")) }
    private val _state = MutableStateFlow(UiState())
    val state: StateFlow<UiState> = _state.asStateFlow()
    private var job: Job? = null
    private var tripo: TripoSR? = null

    /** Select parts (tap): editor session state + the AI encode / prompt calls (runs outside the Running screen, with its own progress). */
    val partsEditor = PartsController(viewModelScope, runner, { s.threads }, { busy }, {
        android.app.ActivityManager.MemoryInfo().also { app.getSystemService(android.app.ActivityManager::class.java).getMemoryInfo(it) }.totalMem
    })

    private val packJobs = HashMap<String, Job>() // before init: refreshEngines() reads it
    init {
        refreshEngines()
        refreshLibrary()
    }

    private val s get() = settings.value

    // ---------- navigation ----------
    fun go(d: Dest) = _state.update { it.copy(stack = it.stack + d, failure = null) }

    fun tab(d: Dest) = _state.update { it.copy(stack = listOf(Dest.Home) + if (d == Dest.Home) emptyList() else listOf(d)) }

    /** @return false when already at the root so the activity can finish. */
    fun back(): Boolean {
        val st = _state.value
        if (st.dest == Dest.Running) { cancel(); return true }
        if (st.stack.size <= 1) return false
        if (st.dest is Dest.Parts) partsEditor.close()
        _state.update { it.copy(stack = it.stack.dropLast(1)) }
        return true
    }

    fun dismissFailure() = _state.update { it.copy(failure = null) }

    fun updateSettings(f: (Settings) -> Settings) = settingsStore.update(f)

    // ---------- engines ----------
    fun refreshEngines() {
        val st = _state.value
        // leave in-progress installs alone, and keep a Failed status (and its error text) until the user retries or the engine is ready
        val busyB = packBusy("models") || st.modelStatus is ModelStatus.Downloading || st.modelStatus is ModelStatus.Verifying ||
            (st.modelStatus is ModelStatus.Failed && !models.isReady())
        val busyA = packBusy("runtime") || st.runtime is RuntimeStatus.Downloading || st.runtime is RuntimeStatus.Verifying ||
            st.runtime is RuntimeStatus.Extracting || (st.runtime is RuntimeStatus.Failed && !runtime.isReady())
        _state.update {
            it.copy(
                modelStatus = if (busyB) it.modelStatus else if (models.isReady()) ModelStatus.Ready else ModelStatus.Missing(models.dir.path),
                runtime = if (busyA) it.runtime else if (runtime.isReady()) RuntimeStatus.Ready else RuntimeStatus.NotInstalled,
            )
        }
    }

    /** Running install / uninstall / restore jobs by pack folder name (main thread only): one at a time per pack, so uninstall can cancel an install first. */

    private fun packBusy(key: String) = packJobs[key]?.isActive == true

    /** Runs [block] as [key]'s only job. Ignored (with a message) while that pack is busy or a folder backup/restore runs; [replace] cancels the running job first. */
    private fun packTask(key: String, replace: Boolean = false, block: suspend () -> Unit) {
        val old = packJobs[key]?.takeIf { it.isActive }
        if (old != null && !replace || !replace && _state.value.packFolder != null) {
            fail("Already in progress", "Wait for the current download or copy to finish.")
            return
        }
        val j = viewModelScope.launch(start = kotlinx.coroutines.CoroutineStart.LAZY) {
            old?.cancelAndJoin()
            try { block() } finally { if (packJobs[key] === coroutineContext[Job]) packJobs.remove(key) }
        }
        packJobs[key] = j
        j.start()
    }

    fun downloadModels() = packTask("models") {
        runCatching { models.download { m -> _state.update { it.copy(modelStatus = m) } } }
            .onFailure { e -> if (e !is CancellationException) _state.update { it.copy(modelStatus = ModelStatus.Failed(e.message ?: e.toString())) } }
    }

    fun verifyPushedModels() = viewModelScope.launch {
        runCatching { models.verifyLocal { m -> _state.update { it.copy(modelStatus = m) } } }
            .onFailure { e -> _state.update { it.copy(modelStatus = ModelStatus.Failed(e.message ?: e.toString())) } }
    }

    fun deleteModels() = packTask("models", replace = true) {
        withContext(Dispatchers.IO) { models.delete() }
        _state.update { it.copy(modelStatus = ModelStatus.Missing(models.dir.path)) }
    }

    fun installRuntime() = packTask("runtime") {
        runCatching { runtime.install { r -> _state.update { it.copy(runtime = r) } } }
            .onFailure { e -> if (e !is CancellationException) _state.update { it.copy(runtime = RuntimeStatus.Failed(e.message ?: e.toString())) } }
    }

    fun uninstallRuntime() = packTask("runtime", replace = true) {
        withContext(Dispatchers.IO) { runtime.uninstall() }
        _state.update { it.copy(runtime = RuntimeStatus.NotInstalled) }
    }

    // ---------- library ----------
    fun refreshLibrary() = viewModelScope.launch(Dispatchers.IO) {
        val list = library.list()
        val mb = library.bytesUsed() / 1_000_000
        _state.update { it.copy(models = list, storageMb = mb) }
    }

    fun setFilter(f: Source?) = _state.update { it.copy(filter = f) }
    fun setQuery(q: String) = _state.update { it.copy(query = q) }
    fun model(id: String) = _state.value.models.firstOrNull { it.id == id } ?: library.get(id)
    fun rename(m: Model, name: String) = viewModelScope.launch(Dispatchers.IO) { library.rename(m, name); refreshLibrary() }
    fun delete(m: Model) = viewModelScope.launch(Dispatchers.IO) { library.delete(m); refreshLibrary() }
    fun clearLibrary() = viewModelScope.launch(Dispatchers.IO) { library.clear(); refreshLibrary() }

    fun saveFile(file: File, out: OutputStream) = viewModelScope.launch(Dispatchers.IO) {
        runCatching { out.use { o -> file.inputStream().use { it.copyTo(o) } } }
            .onFailure { e -> fail("Export failed", e.message ?: e.toString()) }
    }

    /** Converts a model for an engine (bx_export preset) in Blender, then hands the file to the save dialog. */
    fun exportPreset(m: Model, preset: ExportPreset) {
        if (!runtime.isReady()) { go(Dest.Settings); return }
        if (busy) { fail("Busy", BUSY_MSG); return }
        stopPreview()
        _state.update { it.copy(exporting = preset.label) }
        job = viewModelScope.launch {
            runCatching {
                val f = runner.export(m.glb, preset.id, m.name, s.threadCount()) {}
                // Keep a copy outside the job dir, which the next Blender run wipes.
                f.copyTo(File(getApplication<Application>().cacheDir, "export/${f.name}"), overwrite = true)
            }.onSuccess { f -> _state.update { it.copy(exporting = null, exportReady = f to m.name) } }
                .onFailure { e ->
                    _state.update { it.copy(exporting = null) }
                    if (e !is CancellationException) fail("${preset.label} export failed", e.message ?: e.toString())
                }
        }
    }

    fun exportHandled() = _state.update { it.copy(exportReady = null) }

    /** Text-to-3D model flagged by the quality gate: ask Claude to fix the causes, then run it again. */
    fun fixQualityWithAi(m: Model) {
        val script = m.script?.readText() ?: return
        val issues = m.quality?.let { it.errors + it.warnings }.orEmpty()
        if (issues.isEmpty() || s.apiKey.isBlank()) return
        editText { it.copy(description = it.description.ifBlank { m.detail }, writing = true) }
        go(Dest.Text)
        viewModelScope.launch {
            runCatching { writer.fixQuality(s.apiKey, s.apiModel, _state.value.text.description, script, issues) }
                .onSuccess { nd -> editText { it.copy(writing = false, draft = nd) }; runText() }
                .onFailure { e -> editText { it.copy(writing = false) }; fail("AI fix failed", e.message ?: e.toString()) }
        }
    }

    // ---------- inputs ----------
    /** The next picked image goes to this Hunyuan3D-2mv view slot (1 left, 2 back, 3 right); 0 = the main photo. */
    fun pickView(view: Int) { pendingView = view }
    private var pendingView = 0
    fun clearViews() = _state.update { it.copy(views = emptyMap()) }

    fun pickImage(uri: Uri, mode: PhotoMode) = viewModelScope.launch {
        val view = pendingView
        pendingView = 0
        runCatching { withContext(Dispatchers.IO) { decode(uri) } }
            .onSuccess { bmp -> _state.update { if (view == 0) it.copy(image = bmp) else it.copy(views = it.views + (view to bmp)) }; if (_state.value.dest !is Dest.Photo) go(Dest.Photo(mode)) }
            .onFailure { e -> fail("Could not open image", e.message ?: e.toString()) }
    }

    fun editBuilder(f: (BuilderSpec) -> BuilderSpec) {
        _state.update { it.copy(builder = f(it.builder)) }
        schedulePreview()
    }

    private var previewJob: Job? = null

    // ---------- Body Creator ----------
    val bodyPack = BodyPack(app)
    val texPack = TexPack(app)
    val esrganPack = EsrganPack(app)
    val hunyuanPack = HunyuanPack(app)
    val hunyuanMvPack = HunyuanMvPack(app)
    val curioPack = CurioPack(app)
    val unirigPack = UnirigPack(app)
    val hunyuanPaintPack = HunyuanPaintPack(app)
    val p3samPack = P3samPack(app)
    private var hunyuan: HunyuanShape? = null
    private var morph: BodyMorph? = null
    private var morphJob: Job? = null

    init { // after bodyPack is initialized (Kotlin runs initializers in declaration order)
        if (bodyPack.isReady()) _state.update { it.copy(bodyPack = PackStatus.Ready) }
        if (texPack.isReady()) _state.update { it.copy(texPack = PackStatus.Ready) }
        if (esrganPack.isReady()) _state.update { it.copy(esrganPack = PackStatus.Ready) }
        if (hunyuanPack.isReady()) _state.update { it.copy(hunyuanPack = PackStatus.Ready) }
        if (hunyuanMvPack.isReady()) _state.update { it.copy(hunyuanMvPack = PackStatus.Ready) }
        if (unirigPack.isReady()) _state.update { it.copy(unirigPack = PackStatus.Ready) }
        if (hunyuanPaintPack.isReady()) _state.update { it.copy(hunyuanPaintPack = PackStatus.Ready) }
        if (p3samPack.isReady()) _state.update { it.copy(p3samPack = PackStatus.Ready) }
        File(app.filesDir, "trellis").deleteRecursively() // TRELLIS.2 was removed (2mv matches it in half the time): free its 2.8 GB
        File(app.filesDir, "rigpack").deleteRecursively() // Rig with AI was removed: free its ~1 GB pack
    }

    private fun packs() = listOf(bodyPack, texPack, esrganPack, hunyuanPack, hunyuanMvPack, unirigPack, hunyuanPaintPack, p3samPack)

    fun backupPacks(tree: android.net.Uri) = viewModelScope.launch {
        if (_state.value.packFolder != null) return@launch
        runCatching {
            val show: (String) -> Unit = { t -> _state.update { it.copy(packFolder = t) } }
            com.smitnk.img23d.body.PackFolder.backup(getApplication(), tree, models.dir, models.isReady(), show)
            for (p in packs()) com.smitnk.img23d.body.PackFolder.backup(getApplication(), tree, p, show)
        }.onFailure { e -> fail("Backup failed", e.message ?: e.toString()) }
        _state.update { it.copy(packFolder = null) }
    }

    fun restorePacks(tree: android.net.Uri) = viewModelScope.launch {
        if (packJobs.values.any { it.isActive } || _state.value.packFolder != null) { fail("Already in progress", "Wait for the current download or copy to finish."); return@launch }
        val found = mutableListOf<String>()
        runCatching {
            val show: (String) -> Unit = { t -> _state.update { it.copy(packFolder = t) } }
            if (com.smitnk.img23d.body.PackFolder.restore(getApplication(), tree, models.dir, "model_info.json", { models.markVerified() }, show) { models.unmarkVerified() }) {
                found += "models"
                _state.update { it.copy(modelStatus = ModelStatus.Ready) }
            }
            for (p in packs()) if (com.smitnk.img23d.body.PackFolder.restore(getApplication(), tree, p, show)) found += p.dir.name
        }.onFailure { e -> fail("Restore failed", e.message ?: e.toString()) }
        _state.update {
            it.copy(packFolder = null,
                bodyPack = if (bodyPack.isReady()) PackStatus.Ready else it.bodyPack,
                texPack = if (texPack.isReady()) PackStatus.Ready else it.texPack,
                esrganPack = if (esrganPack.isReady()) PackStatus.Ready else it.esrganPack,
                hunyuanPack = if (hunyuanPack.isReady()) PackStatus.Ready else it.hunyuanPack,
                hunyuanMvPack = if (hunyuanMvPack.isReady()) PackStatus.Ready else it.hunyuanMvPack,
                unirigPack = if (unirigPack.isReady()) PackStatus.Ready else it.unirigPack,
                hunyuanPaintPack = if (hunyuanPaintPack.isReady()) PackStatus.Ready else it.hunyuanPaintPack,
                p3samPack = if (p3samPack.isReady()) PackStatus.Ready else it.p3samPack)
        }
        if (found.isEmpty()) fail("Nothing to restore", "That folder has no pack backup. Pick the folder you backed up to (it holds bodypack / texgen / hunyuan / hunyuanmv).")
    }

    /** One engine's pack to / from a folder: key = its folder name (models, texgen, hunyuan, hunyuanmv, bodypack). */
    fun backupOne(key: String, tree: android.net.Uri) = packTask(key) {
        val show: (String) -> Unit = { t -> _state.update { it.copy(packFolder = t) } }
        runCatching {
            if (key == "models") {
                if (!models.isReady()) error("TripoSR isn't fully installed yet")
                com.smitnk.img23d.body.PackFolder.backup(getApplication(), tree, models.dir, true, show)
            } else {
                val p = packs().first { it.dir.name == key }
                if (!p.isReady()) error("This pack isn't fully installed yet")
                com.smitnk.img23d.body.PackFolder.backup(getApplication(), tree, p, show)
            }
        }.onFailure { e -> fail("Save failed", e.message ?: e.toString()) }
        _state.update { it.copy(packFolder = null) }
    }

    fun restoreOne(key: String, tree: android.net.Uri) = packTask(key) {
        val show: (String) -> Unit = { t -> _state.update { it.copy(packFolder = t) } }
        runCatching {
            val ok = if (key == "models") com.smitnk.img23d.body.PackFolder.restore(getApplication(), tree, models.dir, "model_info.json", { models.markVerified() }, show) { models.unmarkVerified() }
            else com.smitnk.img23d.body.PackFolder.restore(getApplication(), tree, packs().first { it.dir.name == key }, show)
            if (!ok) error("No saved \"$key\" pack there. Pick the folder you saved to, or its \"$key\" folder.")
        }.onFailure { e -> fail("Load failed", e.message ?: e.toString()) }
        _state.update {
            it.copy(packFolder = null, modelStatus = if (models.isReady()) ModelStatus.Ready else it.modelStatus,
                texPack = if (texPack.isReady()) PackStatus.Ready else it.texPack,
                esrganPack = if (esrganPack.isReady()) PackStatus.Ready else it.esrganPack,
                hunyuanPack = if (hunyuanPack.isReady()) PackStatus.Ready else it.hunyuanPack,
                hunyuanMvPack = if (hunyuanMvPack.isReady()) PackStatus.Ready else it.hunyuanMvPack,
                unirigPack = if (unirigPack.isReady()) PackStatus.Ready else it.unirigPack,
                hunyuanPaintPack = if (hunyuanPaintPack.isReady()) PackStatus.Ready else it.hunyuanPaintPack,
                p3samPack = if (p3samPack.isReady()) PackStatus.Ready else it.p3samPack)
        }
    }

    fun uninstallHunyuanPack() = packTask("hunyuan", replace = true) {
        withContext(Dispatchers.IO) { hunyuanPack.uninstall() }
        _state.update { it.copy(hunyuanPack = PackStatus.NotInstalled) }
    }

    fun uninstallHunyuanMvPack() = packTask("hunyuanmv", replace = true) {
        withContext(Dispatchers.IO) { hunyuanMvPack.uninstall() }
        _state.update { it.copy(hunyuanMvPack = PackStatus.NotInstalled) }
    }

    fun installHunyuanMvPack() = packTask("hunyuanmv") {
        runCatching { hunyuanMvPack.install { st -> _state.update { it.copy(hunyuanMvPack = st) } } }
            .onFailure { e -> if (e !is CancellationException) _state.update { it.copy(hunyuanMvPack = PackStatus.Failed(e.message ?: e.toString())) } }
    }

    fun installHunyuanPack() = packTask("hunyuan") {
        runCatching { hunyuanPack.install { st -> _state.update { it.copy(hunyuanPack = st) } } }
            .onFailure { e -> if (e !is CancellationException) _state.update { it.copy(hunyuanPack = PackStatus.Failed(e.message ?: e.toString())) } }
    }

    fun uninstallUnirigPack() = packTask("unirig", replace = true) {
        withContext(Dispatchers.IO) { unirigPack.uninstall() }
        _state.update { it.copy(unirigPack = PackStatus.NotInstalled) }
    }

    fun installUnirigPack() = packTask("unirig") {
        runCatching { unirigPack.install { st -> _state.update { it.copy(unirigPack = st) } } }
            .onFailure { e -> if (e !is CancellationException) _state.update { it.copy(unirigPack = PackStatus.Failed(e.message ?: e.toString())) } }
    }

    fun uninstallHunyuanPaintPack() = packTask("hunyuanpaint", replace = true) {
        withContext(Dispatchers.IO) { hunyuanPaintPack.uninstall() }
        _state.update { it.copy(hunyuanPaintPack = PackStatus.NotInstalled) }
    }

    fun installHunyuanPaintPack() = packTask("hunyuanpaint") {
        runCatching { hunyuanPaintPack.install { st -> _state.update { it.copy(hunyuanPaintPack = st) } } }
            .onFailure { e -> if (e !is CancellationException) _state.update { it.copy(hunyuanPaintPack = PackStatus.Failed(e.message ?: e.toString())) } }
    }

    fun uninstallP3samPack() = packTask("p3sam", replace = true) {
        withContext(Dispatchers.IO) { p3samPack.uninstall() }
        _state.update { it.copy(p3samPack = PackStatus.NotInstalled) }
    }

    fun installP3samPack() = packTask("p3sam") {
        runCatching { p3samPack.install { st -> _state.update { it.copy(p3samPack = st) } } }
            .onFailure { e -> if (e !is CancellationException) _state.update { it.copy(p3samPack = PackStatus.Failed(e.message ?: e.toString())) } }
    }

    fun uninstallEsrganPack() = packTask("esrgan", replace = true) {
        withContext(Dispatchers.IO) { esrganPack.uninstall() }
        _state.update { it.copy(esrganPack = PackStatus.NotInstalled) }
    }

    fun installEsrganPack() = packTask("esrgan") {
        runCatching { esrganPack.install { st -> _state.update { it.copy(esrganPack = st) } } }
            .onFailure { e -> if (e !is CancellationException) _state.update { it.copy(esrganPack = PackStatus.Failed(e.message ?: e.toString())) } }
    }

    fun uninstallTexPack() = packTask("texgen", replace = true) {
        withContext(Dispatchers.IO) { texPack.uninstall() }
        _state.update { it.copy(texPack = PackStatus.NotInstalled) }
    }

    fun installTexPack() = packTask("texgen") {
        runCatching { texPack.install { st -> _state.update { it.copy(texPack = st) } } }
            .onFailure { e -> if (e !is CancellationException) _state.update { it.copy(texPack = PackStatus.Failed(e.message ?: e.toString())) } }
    }

    /**
     * Paint texture, all on the phone: Blender renders back/left/right from the model's own colours, the texture AI
     * (LCM img2img, core TextureDiffusion) repaints each render, then texproject.py projects the repaints plus the
     * source photo (front) onto the mesh and bakes one UV texture.
     */
    fun paintTexture(m: Model) {
        if (!runtime.isReady()) { go(Dest.Settings); return }
        val ai = s.paintAi
        if (!ai && m.photo == null) { fail("Paint texture", "This model has no saved photo (made before this version). Turn on \"AI paints the sides\" in Settings, or make the model again."); return }
        if (ai && !texPack.isReady()) { installTexPack(); return }
        launchJob("Paint texture", "Blender", if (ai) 3 else 1) { report ->
            val tex = File(runner.jobIn.apply { mkdirs() }, "tex").apply { deleteRecursively(); mkdirs() }
            m.glb.copyTo(File(runner.jobIn, "input.glb"), overwrite = true)
            val views = if (ai) PAINT_VIEWS else emptyList()
            // TripoSR output (and refines of it) faces +Y in Blender; Blender-built characters face -Y.
            val facing = if (m.source in setOf(Source.PHOTO, Source.CHARACTER, Source.REFINED)) "+y" else "-y"
            val renders = if (views.isEmpty()) tex else runner.renderViews(listOf("--in", "/opt/job/input.glb", "--render", views.joinToString(","), "--facing", facing), s.threadCount()) { report.line(it) }
            if (ai) report.step(2, "Texture AI")
            val td by lazy { TextureDiffusion(texPack.dir, texPack.unet, s.threadCount()) }
            val entries = org.json.JSONArray()
            m.photo?.let { it.copyTo(File(tex, "front.png"), overwrite = true); entries.put(JSONObject().put("image", "front.png").put("view", "front").put("weight", 8)) } // weight 8: the real photo beats AI views
            views.forEachIndexed { i, v ->
                coroutineContext.ensureActive()
                report.stage("Painting $v view (${i + 1}/${views.size})", i.toFloat() / views.size)
                val bmp = android.graphics.BitmapFactory.decodeFile(File(renders, "render_$v.png").path)
                    ?: throw IllegalStateException("Blender did not render the $v view")
                val alpha = FloatArray(TextureDiffusion.SIZE * TextureDiffusion.SIZE)
                val init = TextureDiffusion.toChw(rgbaOf(bmp), bmp.width, bmp.height, alpha)
                val out = td.paint(init, TextureDiffusion.VIEWS.indexOf(v), 4, PAINT_STRENGTH, TextureDiffusion.seeded(v.hashCode().toLong()), null)
                bitmapOf(TextureDiffusion.toRgba(out, alpha), TextureDiffusion.SIZE).compressTo(File(tex, "$v.png"))
                entries.put(JSONObject().put("image", "$v.png").put("view", v))
            }
            File(tex, "views.json").writeText(entries.toString())
            if (ai) report.step(3, "Blender")
            val b = blender("texproject.py", listOf("--in", "/opt/job/input.glb", "--views", "/opt/job/tex/views.json", "--res", "2048", "--facing", facing), report)
            saveBlender(b, "${m.name} painted", m.source, thumbFile = m.thumbnail, detail = "AI-painted texture of ${m.name}")
                .also { n -> m.copyPhotosTo(n) }
        }
    }

    fun installBodyPack() = packTask("bodypack") {
        runCatching { bodyPack.install { st -> _state.update { it.copy(bodyPack = st) } } }
            .onFailure { e -> if (e !is CancellationException) _state.update { it.copy(bodyPack = PackStatus.Failed(e.message ?: e.toString())) } }
        if (bodyPack.isReady()) refreshBodyPreview()
    }

    fun editBody(f: (BodySpec) -> BodySpec) {
        _state.update { it.copy(body = f(it.body)) }
        refreshBodyPreview()
    }

    /** Morphs on a background thread; a newer edit cancels the older morph, so dragging stays responsive. */
    fun refreshBodyPreview() {
        if (!bodyPack.isReady()) return
        morphJob?.cancel()
        morphJob = viewModelScope.launch(Dispatchers.Default) {
            val m = morph ?: BodyMorph(bodyPack.dir).also { morph = it }
            val spec = _state.value.body
            val v = m.morph(spec.macros, spec.sliders)
            ensureActive()
            val c = parseHex(spec.skin)
            _state.update { it.copy(bodyPreview = GltfMesh.fromIndexed(v, m.triangles, c)) }
        }
    }

    fun bodySliders(): Map<String, Pair<String?, String>> = morph?.let { BodyMorph.sliderTargets(it.modifiers) }.orEmpty()

    fun runBody() = blenderJob(if (_state.value.body.fit) "Fit character to model" else "Body Creator") { report ->
        val spec = _state.value.body
        val json = JSONObject(spec.toJson())
        spec.reference?.let { id ->
            val refModel = library.get(id)
            val ref = refModel?.glb ?: throw IllegalStateException("The reference model was deleted; remove it in Body Creator")
            ref.copyTo(File(runner.jobIn.apply { mkdirs() }, "ref.glb"), overwrite = true)
            if (refModel.source in setOf(Source.PHOTO, Source.CHARACTER, Source.REFINED)) json.put("ref_facing", "+y")
            refModel.photo?.let { it.copyTo(File(runner.jobIn, "ref_photo.png"), overwrite = true); json.put("ref_photo", "/opt/job/ref_photo.png") }
        }
        File(runner.jobIn.apply { mkdirs() }, "body_spec.json").writeText(json.toString())
        val b = blender("body_creator.py", listOf("--pack", "/opt/bodypack", "--spec", "/opt/job/body_spec.json"), report)
        // Keep editing from what was built (after a fit: the fitted sliders).
        b.info.optJSONObject("spec")?.let { j -> _state.update { it.copy(body = BodySpec.fromJson(j)) }; refreshBodyPreview() }
        saveBlender(b, spec.name, Source.BODY, detail = "Body Creator · ${b.info.optDouble("height_m", 0.0).let { "%.2f m".format(it) }}" +
            if (spec.reference != null) " · fitted to ${spec.referenceName}" else "")
    }

    /** Body Creator fitted to any library model (TripoSR photo mesh, refined, imported...): sliders, then wrap + colours. */
    fun fitBodyTo(m: Model) {
        if (!bodyPack.isReady()) { go(Dest.Body); return }
        val photo = m.source == Source.PHOTO || m.source == Source.CHARACTER || m.source == Source.REFINED
        _state.update {
            it.copy(body = it.body.copy(name = "${m.name} (Body)", reference = m.id, referenceName = m.name, fit = true, wrap = 0.3f,
                refColors = photo, clothes = if (photo) emptyList() else it.body.clothes, hair = if (photo) null else it.body.hair))
        }
        runBody()
    }

    /** Re-open a Body Creator model in the editor with the exact settings it was built from. */
    fun openBodyEditor(m: Model) {
        val spec = runCatching { JSONObject(File(m.dir, "meta.json").readText()).getJSONObject("extra").getJSONObject("spec") }.getOrNull() ?: return
        _state.update { it.copy(body = BodySpec.fromJson(spec)) }
        refreshBodyPreview()
        go(Dest.Body)
    }

    private fun parseHex(h: String): FloatArray = runCatching {
        val c = android.graphics.Color.parseColor(h)
        floatArrayOf(((c shr 16) and 255) / 255f, ((c shr 8) and 255) / 255f, (c and 255) / 255f)
    }.getOrDefault(floatArrayOf(0.8f, 0.65f, 0.55f))

    /** Quick unrigged build after the user stops editing, so the Builder shows the real character, not just options. */
    fun schedulePreview(delayMs: Long = 1200) {
        if (!runtime.isReady() || busy) return
        stopPreview()
        val self = viewModelScope.launch {
            delay(delayMs)
            _state.update { it.copy(builderPreviewBusy = true) }
            try {
                val spec = _state.value.builder
                val b = runner.run("character_builder.py", spec.copy(smooth = minOf(spec.smooth, 1)).args(rig = false, blend = false),
                    s.threadCount(), postprocess = false) {}
                val f = File(getApplication<Application>().cacheDir, "builder-preview.glb")
                val tmp = File(f.parentFile, "builder-preview.glb.tmp")
                b.glb.copyTo(tmp, overwrite = true)
                java.nio.file.Files.move(tmp.toPath(), f.toPath(), java.nio.file.StandardCopyOption.ATOMIC_MOVE, java.nio.file.StandardCopyOption.REPLACE_EXISTING) // viewer never sees a half-written file
                _state.update { it.copy(builderPreview = f, builderPreviewVersion = it.builderPreviewVersion + 1) }
            } catch (e: CancellationException) {
                throw e
            } catch (_: Exception) {
                // a failed preview is not an error worth a dialog; the real build reports it
            } finally {
                if (previewJob === coroutineContext[Job]) _state.update { it.copy(builderPreviewBusy = false) }
            }
        }
        previewJob = self
    }

    fun importScript(uri: Uri) = viewModelScope.launch {
        runCatching {
            withContext(Dispatchers.IO) {
                val cr = getApplication<Application>().contentResolver
                val name = uri.lastPathSegment?.substringAfterLast('/') ?: "script.py"
                val code = cr.openInputStream(uri)!!.use { it.readBytes() }
                require(code.size < 1_000_000) { "Script is larger than 1 MB" }
                name to String(code)
            }
        }.onSuccess { (n, c) -> _state.update { it.copy(script = it.script.copy(fileName = n, code = c)) } }
            .onFailure { e -> fail("Could not read script", e.message ?: e.toString()) }
    }

    fun loadExampleScript() = _state.update {
        it.copy(script = it.script.copy(fileName = "robot.py", code = ScriptAssets.read(getApplication(), "examples/robot.py")))
    }

    fun setScriptParams(p: String) = _state.update { it.copy(script = it.script.copy(params = p)) }

    fun scriptContract() = ScriptAssets.read(getApplication(), "SCRIPT_CONTRACT.md")

    fun editText(f: (TextState) -> TextState) = _state.update { it.copy(text = f(it.text)) }

    fun setPreset(name: String, colors: Map<String, String>) = _state.update { it.copy(presetName = name, presetColors = colors) }

    // ---------- AI script writing (optional, cloud) ----------
    fun writeTextScript() {
        val t = _state.value.text
        if (t.description.isBlank() || t.writing) return
        editText { it.copy(writing = true, draft = null) }
        viewModelScope.launch {
            runCatching { writer.write(s.apiKey, s.apiModel, t.description, t.style, t.detail) }
                .onSuccess { d -> editText { it.copy(writing = false, draft = d, lastLog = "") } }
                .onFailure { e -> editText { it.copy(writing = false) }; fail("Script writing failed", e.message ?: e.toString()) }
        }
    }

    fun repairTextScript() {
        val t = _state.value.text
        val d = t.draft ?: return
        dismissFailure()
        editText { it.copy(writing = true) }
        viewModelScope.launch {
            runCatching { writer.repair(s.apiKey, s.apiModel, t.description, d.script, t.lastLog) }
                .onSuccess { nd -> editText { it.copy(writing = false, draft = nd) }; runText() }
                .onFailure { e -> editText { it.copy(writing = false) }; fail("Repair failed", e.message ?: e.toString()) }
        }
    }

    // ---------- jobs ----------
    fun runPhoto(mode: PhotoMode) {
        val rawBmp = _state.value.image ?: return
        val useMv = s.hunyuanMv && hunyuanMvPack.isReady()
        val useHunyuan = useMv || (s.hunyuan && hunyuanPack.isReady())
        val rawViews = if (useMv) _state.value.views else emptyMap()
        val enhance = s.enhancePhoto
        if (enhance && !esrganPack.isReady()) { go(Dest.Settings); return }
        if (!useHunyuan && _state.value.modelStatus != ModelStatus.Ready) { go(Dest.Settings); return }
        if (mode == PhotoMode.CHARACTER && !runtime.isReady()) { go(Dest.Settings); return }
        val steps = if (mode == PhotoMode.CHARACTER) 2 else 1
        viewCutouts = emptyMap()
        launchJob(if (mode == PhotoMode.CHARACTER) "Photo → Character" else "Photo → 3D",
            if (useHunyuan) "Hunyuan3D" else "TripoSR", steps) { report ->
            // optional: Real-ESRGAN x4 then back down to the engine's input size, on the photo and (2mv) every extra view
            var bmp = rawBmp
            var views = rawViews
            if (enhance) {
                val enhancer = PhotoEnhancer(esrganPack, s.threadCount())
                val total = 1 + rawViews.size
                var n = 0
                fun label() = if (total == 1) "Enhancing photo" else "Enhancing photo (view ${n + 1}/$total)"
                fun one(b: Bitmap) = enhancer.enhance(b) { f -> report.stage(label(), f) }.also { n++ }
                report.stage(label(), null)
                bmp = one(rawBmp)
                views = rawViews.toSortedMap().mapValues { (_, b) -> one(b) }
                report.line("Photo enhance: ${enhancer.backend}")
            }
            val (res, opt) = if (useHunyuan) hunyuan3d(bmp, report, useMv, views) else tripoSR(bmp, report)
            val engine = if (useMv) "Hunyuan3D-2mv ${s.hunyuanOctree}³ · ${views.size + 1} view${if (views.isEmpty()) "" else "s"}${if (s.hunyuanFast) " fast" else ""}"
                else if (useHunyuan) "Hunyuan3D-2mini ${s.hunyuanOctree}³${if (s.hunyuanFast) " fast" else ""}" else "TripoSR ${opt.resolution}³"
            val thumb = previewBitmap(res.preprocessed)
            if (mode == PhotoMode.MESH) {
                library.add("Photo model", Source.PHOTO, { f -> f.outputStream().buffered().use { res.mesh.writeGlb(it) } },
                    res.mesh.vertexCount(), res.mesh.faceCount(), resolution = opt.resolution, timings = res.timingsMs,
                    peakMemMb = 0, detail = engine, thumbnail = thumb).also { savePhoto(it, res) }
            } else {
                val input = File(runner.jobIn.apply { mkdirs() }, "input.glb")
                input.outputStream().buffered().use { res.mesh.writeGlb(it) }
                report.step(2, "Blender")
                val b = blender("refine_mesh.py", refineArgs("Photo character", fine = useHunyuan), report)
                saveBlender(b, "Photo character", Source.CHARACTER, res.timingsMs, thumb = thumb, detail = "$engine + Blender refine")
                    .also { savePhoto(it, res) }
            }
        }
    }

    fun refine(m: Model) {
        if (!runtime.isReady()) { go(Dest.Settings); return }
        launchJob("Refine in Blender", "Blender", 1) { report ->
            m.glb.copyTo(File(runner.jobIn.apply { mkdirs() }, "input.glb"), overwrite = true)
            val b = blender("refine_mesh.py", refineArgs("${m.name} refined"), report)
            saveBlender(b, "${m.name} refined", Source.REFINED, thumbFile = m.thumbnail, detail = "Blender refine of ${m.name}")
                .also { n -> m.copyPhotosTo(n) }
        }
    }

    /** Smart Mesh: clean + CurioMesh quad retopology to a game / animation face target. Downloads its small pack on first use. */
    fun smartMesh(m: Model, use: String, faces: Int) {
        if (!runtime.isReady()) { go(Dest.Settings); return }
        launchJob("Smart Mesh", "Blender", 1) { report ->
            if (!curioPack.isReady()) {
                report.stage("Downloading CurioMesh (~5 MB, once)", null)
                curioPack.install { }
            }
            m.glb.copyTo(File(runner.jobIn.apply { mkdirs() }, "input.glb"), overwrite = true)
            val label = when (use) { "LOW_POLY" -> "low poly"; "ANIMATION" -> "animation"; else -> "game" }
            val b = blender("smart_mesh.py", listOf("--in", "/opt/job/input.glb", "--name", "${m.name} $label", "--use", use, "--faces", faces.toString()), report)
            saveBlender(b, "${m.name} $label", Source.REFINED, thumbFile = m.thumbnail, detail = "Smart Mesh ($label, ${faces / 1000}k quads, CurioMesh) of ${m.name}")
                .also { n -> m.copyPhotosTo(n) }
        }
    }

    /**
     * Repair Mesh (no AI, no download): weld duplicate vertices, fill holes, make the mesh a watertight manifold and drop floating
     * bits smaller than [minPiecePct] % of the volume. Saved as a new "<name> repaired" model; the original is untouched.
     */
    fun repairMesh(m: Model, minPiecePct: Float) {
        launchJob("Repair Mesh", "Manifold", 1) { report ->
            report.stage("Reading ${m.name}", null)
            val src = GltfMesh(m.glb.readBytes())
            report.line("Read ${"%,d".format(src.indices.size / 3)} triangles, ${"%,d".format(src.positions.size / 3)} vertices")
            report.stage("Welding, filling holes, making watertight", null)
            val t0 = System.currentTimeMillis()
            val r = MeshRepair.repair(src.positions, src.indices, src.colors, minPiecePct.toDouble())
            val ms = System.currentTimeMillis() - t0
            report.line("Welded ${r.welded} vertices, filled ${r.holesFilled} holes, removed ${r.piecesRemoved} floating pieces")
            report.line(if (r.watertight) "Watertight: yes" else "Watertight: no (${r.status})")
            if (r.indices.isEmpty()) throw IllegalStateException("Nothing was left after repairing this mesh.")
            report.stage("Saving", null)
            val glb = r.toMesh().toGlb(true)
            val info = JSONObject().put("trisBefore", r.trisBefore).put("trisAfter", r.trisAfter).put("watertight", r.watertight)
                .put("piecesRemoved", r.piecesRemoved).put("holesFilled", r.holesFilled).put("welded", r.welded).put("minPiecePct", minPiecePct.toDouble())
            library.add(
                name = "${m.name} repaired", source = Source.REFINED, writeGlb = { f -> f.writeBytes(glb) },
                vertices = r.positions.size / 3, faces = r.indices.size / 3, timings = mapOf("repair" to ms), peakMemMb = 0,
                detail = "Repaired ${m.name}: ${"%,d".format(r.trisBefore)} → ${"%,d".format(r.trisAfter)} triangles, watertight ${if (r.watertight) "yes" else "no"}. " +
                    "Colours kept as vertex colours; UVs, textures and rig are not kept.",
                thumbnailFrom = m.thumbnail, extra = JSONObject().put("repair", info),
            ).also { n -> m.copyPhotosTo(n) }
        }
    }

    /** Rig with UniRig: AI skeleton + skin weights on the phone (~20 min, ~4.3 GB peak). Its ~2.5 GB pack installs from Settings (first tap starts it). */
    fun rigUnirig(m: Model) {
        if (!runtime.isReady()) { go(Dest.Settings); return }
        if (!unirigPack.isReady()) { installUnirigPack(); go(Dest.Settings); return } // one install path: the Settings card shows progress, then tap Rig again
        launchJob("Rig with UniRig", "Blender", 1) { report ->
            val ram = android.app.ActivityManager.MemoryInfo().also {
                getApplication<Application>().getSystemService(android.app.ActivityManager::class.java).getMemoryInfo(it)
            }.totalMem
            if (ram < 6_500_000_000L) throw IllegalStateException("UniRig needs about 4.3 GB of free memory, so a phone with at least 8 GB RAM. This phone has %.1f GB.".format(ram / 1e9))
            m.glb.copyTo(File(runner.jobIn.apply { mkdirs() }, "input.glb"), overwrite = true)
            val b = blender("unirig_rig.py", listOf("--in", "/opt/job/input.glb", "--name", "${m.name} rigged"), report) // 2 threads, nice 10 by default: the phone stays usable
            saveBlender(b, "${m.name} rigged", Source.REFINED, thumbFile = m.thumbnail, detail = "UniRig skeleton + skin weights of ${m.name}")
                .also { n -> m.copyPhotosTo(n) }
        }
    }

    /**
     * Auto Split into parts (P3-SAM, Tencent Hunyuan3D-Part) inside Blender on the phone, ~3-6 min, ~1 GB peak.
     * [target] = wanted number of parts (0 = auto), [pegs] = a peg on one part and a matching hole in its neighbour at the biggest joints,
     * [pegSize] = peg radius relative to the joint (0.2..0.6). Saves "<name> parts" (colour per part) and keeps the ZIP of closed per-part GLBs with it.
     */
    fun autoSplit(m: Model, target: Int, pegs: Boolean, pegSize: Float) {
        if (!runtime.isReady()) { go(Dest.Settings); return }
        if (!p3samPack.isReady()) { installP3samPack(); go(Dest.Settings); return }
        launchJob("Auto Split into parts", "Blender", 1) { report ->
            val ram = android.app.ActivityManager.MemoryInfo().also {
                getApplication<Application>().getSystemService(android.app.ActivityManager::class.java).getMemoryInfo(it)
            }.totalMem
            if (ram < 5_000_000_000L) throw IllegalStateException("Auto Split needs about 1 GB of free memory, so a phone with at least 6 GB RAM. This phone has %.1f GB.".format(ram / 1e9))
            m.glb.copyTo(File(runner.jobIn.apply { mkdirs() }, "input.glb"), overwrite = true)
            val b = blender("p3sam_split.py", listOf("--mesh", "/opt/job/input.glb", "--name", "${m.name} parts",
                "--target", target.toString(), "--pegs", if (pegs) "1" else "0", "--peg-size", pegSize.toString(),
                "--threads", s.threads.toString()), report)
            val zip = File(b.glb.parentFile, "parts.zip")
            val parts = b.info.optInt("parts")
            saveBlender(b, "${m.name} parts", Source.REFINED, thumbFile = m.thumbnail,
                detail = "Auto Split of ${m.name} into $parts parts (P3-SAM)${if (pegs) ", with pegs and holes" else ""}. parts.zip holds one closed GLB per part.")
                .also { n ->
                    m.copyPhotosTo(n)
                    if (zip.isFile) zip.copyTo(File(n.dir, "parts.zip"), overwrite = true)
                }
        }
    }

    /** Select parts (tap): opens the editor (needs the P3-SAM pack like Auto Split; installs it and goes to Settings when missing). */
    fun openParts(m: Model) {
        if (!runtime.isReady()) { go(Dest.Settings); return }
        if (!p3samPack.isReady()) { installP3samPack(); go(Dest.Settings); return }
        go(Dest.Parts(m.id))
    }

    /**
     * Split [m] by the parts picked in the editor ([labelsJson] = labels.json: {"parts":[{"name","faces"}]}). Saves "<name> parts"
     * (coloured preview) as a new model and keeps the ZIP of closed per-part GLBs with it (same Share / Save ZIP buttons as Auto Split).
     */
    fun splitParts(m: Model, labelsJson: String, pegs: Boolean, pegSize: Float) {
        if (!runtime.isReady()) { go(Dest.Settings); return }
        if (!p3samPack.isReady()) { installP3samPack(); go(Dest.Settings); return }
        launchJob("Split into parts", "Blender", 1) { report ->
            val dir = runner.jobIn.apply { mkdirs() }
            m.glb.copyTo(File(dir, "input.glb"), overwrite = true)
            File(dir, "labels.json").writeText(labelsJson)
            val t0 = System.currentTimeMillis()
            val out = runner.runRaw("p3sam_interactive.py",
                listOf("split", "--mesh", "/opt/job/input.glb", "--labels", "/opt/job/labels.json", "--pegs", if (pegs) "1" else "0",
                    "--peg-size", pegSize.toString(), "--out", "/tmp/forge-job"), s.threadCount(), emptyList(), true) { l ->
                report.line(l)
                Regex("""\[step (\d+)/(\d+)]""").find(l)?.let { r -> report.stage("Splitting: step ${r.groupValues[1]} of ${r.groupValues[2]}", r.groupValues[1].toFloat() / r.groupValues[2].toFloat()) }
            }
            val preview = File(out, "preview.glb")
            val zip = File(out, "parts.zip")
            if (!preview.isFile) throw IllegalStateException("The split finished but wrote no preview.glb.")
            // split.json lists the real parts (faces in no picked part become one extra "Rest" part)
            val parts = runCatching { JSONObject(File(out, "split.json").readText()).getJSONArray("parts").length() }
                .getOrDefault(JSONObject(labelsJson).optJSONArray("parts")?.length() ?: 0)
            val g = GltfMesh(preview.readBytes())
            library.add(
                name = "${m.name} parts", source = Source.REFINED, writeGlb = { f -> preview.copyTo(f, overwrite = true) },
                vertices = g.positions.size / 3, faces = g.indices.size / 3, timings = mapOf("blender" to System.currentTimeMillis() - t0), peakMemMb = 0,
                detail = "Split of ${m.name} into $parts hand-picked parts (Select parts)${if (pegs) ", with pegs and holes" else ""}. parts.zip holds one closed GLB per part.",
                thumbnailFrom = m.thumbnail, extra = JSONObject().put("parts", parts),
            ).also { n ->
                m.copyPhotosTo(n)
                if (zip.isFile) zip.copyTo(File(n.dir, "parts.zip"), overwrite = true)
            }
        }
    }

    /** Clean up rig: twist bones (2 per upper arm / forearm, 1 per thigh / shin), re-split skin weights, corrective elbow / knee shape keys; ~1 min, rigged models only. */
    fun cleanupRig(m: Model) {
        if (m.bones <= 0) { fail("Clean up rig", "This model has no rig. Rig it first (Rig with UniRig)."); return }
        blenderJob("Clean up rig (twist bones)") { report ->
            m.glb.copyTo(File(runner.jobIn.apply { mkdirs() }, "input.glb"), overwrite = true)
            val b = blender("rig_cleanup.py", listOf("--in", "/opt/job/input.glb", "--name", "${m.name} rig cleanup"), report)
            saveBlender(b, "${m.name} rig cleanup", Source.REFINED, thumbFile = m.thumbnail, detail = "Twist bones + re-split weights + elbow/knee corrective shape keys of ${m.name}")
                .also { n -> m.copyPhotosTo(n) }
        }
    }

    /**
     * Hunyuan Paint: all-sides AI texture from 1-4 photos (front first), ~15-40 min, ~1.6 GB peak, inside Blender on the phone.
     * [photos] null = the photo the model was made from. Its ~2 GB pack installs from Settings (first tap starts it).
     */
    fun paintHunyuan(m: Model, photos: List<Uri>? = null) {
        if (!runtime.isReady()) { go(Dest.Settings); return }
        if (!hunyuanPaintPack.isReady()) { installHunyuanPaintPack(); go(Dest.Settings); return }
        if (photos == null && m.photos.isEmpty()) { fail("Paint with Hunyuan", "This model has no saved photo. Choose 1 to 4 photos of it instead."); return }
        launchJob("Paint with Hunyuan", "Blender", 1) { report ->
            val ram = android.app.ActivityManager.MemoryInfo().also {
                getApplication<Application>().getSystemService(android.app.ActivityManager::class.java).getMemoryInfo(it)
            }.totalMem
            if (ram < 5_000_000_000L) throw IllegalStateException("Hunyuan Paint needs about 2 GB of free memory, so a phone with at least 6 GB RAM. This phone has %.1f GB.".format(ram / 1e9))
            val dir = runner.jobIn.apply { mkdirs() }
            m.glb.copyTo(File(dir, "input.glb"), overwrite = true)
            dir.listFiles { f -> f.name.startsWith("ref") }?.forEach { it.delete() }
            // the model's own photos: every view it was made from (front first, then left / back / right) with its label, so the
            // colour transfer maps a back photo to the back view; picked photos carry no labels (the script assumes front, back)
            val own = if (photos == null) m.photos else emptyList()
            val refs = withContext(Dispatchers.IO) {
                if (photos == null) own.mapIndexed { i, (_, f) -> File(dir, "ref$i.png").also { f.copyTo(it, overwrite = true) } }
                else photos.take(4).mapIndexed { i, u -> File(dir, "ref$i.png").also { decode(u).compressTo(it) } }
            }
            val b = runner.run("hunyuan_paint.py", listOf("--mesh", "/opt/job/input.glb", "--refs") + refs.map { "/opt/job/${it.name}" } +
                (if (own.isNotEmpty()) listOf("--ref-views") + own.map { it.first } else emptyList()) +
                (if (s.threads > 0) listOf("--threads", s.threads.toString()) else emptyList()) + // 0 = auto: the script picks the big cores
                listOf("--name", "${m.name} painted (Hunyuan)"), s.threadCount()) { l ->
                report.line(l)
                Regex("""\[step (\d+)/(\d+)\]""").find(l)?.let { r -> report.stage("Painting: step ${r.groupValues[1]} of ${r.groupValues[2]}", r.groupValues[1].toFloat() / r.groupValues[2].toFloat()) }
            }
            saveBlender(b, "${m.name} painted (Hunyuan)", m.source, thumbFile = m.thumbnail, detail = "Hunyuan Paint all-sides texture of ${m.name}, ${refs.size} photo${if (refs.size == 1) "" else "s"}${if (own.isNotEmpty()) " (" + own.joinToString("+") { it.first } + ")" else ""}")
                .also { n -> m.copyPhotosTo(n) }
        }
    }

    fun runBuilder() = buildCharacter()

    /** The runner does one Blender process at a time: kill a running preview now (cancel alone waits for its next log line). */
    private fun stopPreview() {
        if (previewJob?.isActive == true) {
            previewJob?.cancel()
            if (_state.value.builderPreviewBusy) runner.cancel()
        }
    }

    private fun buildCharacter() = blenderJob("Character Builder") { report ->
        val spec = _state.value.builder
        val b = blender("character_builder.py", spec.args(s.rig, s.saveBlend), report)
        saveBlender(b, spec.name, Source.BUILDER, detail = "Builder · ${spec.picks.values.joinToString(" · ")}")
    }

    fun runScript() {
        val sc = _state.value.script
        if (sc.code.isBlank()) return
        blenderJob(sc.fileName.ifBlank { "Python script" }) { report ->
            val file = File(runner.jobIn.apply { mkdirs() }, "user_script.py").apply { writeText(sc.code) }
            JSONObject(sc.params.ifBlank { "{}" }) // validate before spending a Blender run
            val name = sc.fileName.removeSuffix(".py").ifBlank { "Custom model" }
            val b = blender("run_custom.py", listOf("--script", "/opt/job/${file.name}", "--name", name, "--params", sc.params.ifBlank { "{}" }) +
                if (s.saveBlend) listOf("--blend") else emptyList(), report)
            saveBlender(b, name, Source.SCRIPT, script = sc.code, detail = "Script ${sc.fileName}")
        }
    }

    fun runText() {
        val t = _state.value.text
        val d = t.draft ?: return
        blenderJob("Text to 3D") { report ->
            val file = File(runner.jobIn.apply { mkdirs() }, "ai_script.py").apply { writeText(d.script) }
            val name = t.description.take(32).trim().ifBlank { "AI character" }
            try {
                val b = blender("run_custom.py", listOf("--script", "/opt/job/${file.name}", "--name", name), report)
                saveBlender(b, name, Source.TEXT, script = d.script, detail = t.description.take(200))
            } catch (e: BlenderException) {
                editText { it.copy(lastLog = e.log.takeLast(80).joinToString("\n")) }
                throw e
            }
        }
    }

    fun runPreset(p: Preset) = blenderJob(p.title) { report ->
        val st = _state.value
        val b = blender("/opt/forge/scripts/generate_model.py", p.args(st.presetName, st.presetColors, s.rig, s.saveBlend), report)
        saveBlender(b, st.presetName.ifBlank { p.title }, Source.PRESET, detail = "Model Forge · ${p.title}")
    }

    /** True until the last job has fully finished, including after cancel() while it unwinds. */
    private val busy get() = job?.isCompleted == false

    fun cancel() {
        job?.cancel() // first, so the coroutine sees cancellation before the killed process looks like a failure/success
        tripo?.cancel()
        hunyuan?.cancel()
        runner.cancel()
    }

    private fun popRunning() = _state.update { st ->
        val i = st.stack.lastIndexOf(Dest.Running)
        if (i < 0) st else st.copy(stack = st.stack.filterIndexed { n, _ -> n != i })
    }

    // ---------- internals ----------
    inner class Report(private val start: Long) {
        fun step(n: Int, engine: String) = _state.update { it.copy(run = it.run.copy(step = n, engine = engine, stage = "", fraction = null, lines = emptyList())) }
        fun stage(text: String, fraction: Float?) = _state.update { it.copy(run = it.run.copy(stage = text, fraction = fraction)) }
        fun line(l: String) = _state.update { it.copy(run = it.run.copy(lines = (it.run.lines + l).takeLast(300), stage = l.take(90))) }
        fun peak() = _state.value.run.peakMb
        val elapsed get() = System.currentTimeMillis() - start
    }

    private fun blenderJob(title: String, block: suspend (Report) -> Model) {
        if (!runtime.isReady()) { go(Dest.Settings); return }
        launchJob(title, "Blender", 1, block)
    }

    private fun launchJob(title: String, engine: String, steps: Int, block: suspend (Report) -> Model) {
        if (busy) { fail("Busy", BUSY_MSG); return } // one job at a time, both engines; a cancelled job still counts until it has fully ended
        stopPreview()
        _state.update { it.copy(run = RunState(title = title, engine = engine, steps = steps), failure = null) }
        go(Dest.Running)
        val svc = android.content.Intent(getApplication(), JobService::class.java).putExtra("title", title)
        getApplication<Application>().startForegroundService(svc)
        val self = viewModelScope.launch {
            val me = coroutineContext[Job]
            val report = Report(System.currentTimeMillis())
            val monitor = launch(Dispatchers.Default) {
                while (isActive) {
                    val mem = MemoryProbe.appTreeRssMb() // app + proot/Blender children
                    _state.update { it.copy(run = it.run.copy(elapsedMs = report.elapsed, memMb = mem, peakMb = maxOf(it.run.peakMb, mem))) }
                    delay(500)
                }
            }
            try {
                val m = withContext(Dispatchers.Default) { block(report) }
                withContext(Dispatchers.IO) { patchPeak(m, report.peak()) }
                refreshLibrary()
                _state.update { st ->
                    val i = st.stack.lastIndexOf(Dest.Running)
                    st.copy(stack = (if (i < 0) st.stack else st.stack.filterIndexed { n, _ -> n != i }) + Dest.Result(m.id))
                }
            } catch (e: CancellationException) {
                popRunning()
            } catch (e: Throwable) {
                val msg = if (e is OutOfMemoryError) "Out of memory. Lower the mesh resolution in Settings." else e.message ?: e.toString()
                val repair = e is BlenderException && _state.value.run.title == "Text to 3D" && s.apiKey.isNotBlank()
                popRunning()
                _state.update { it.copy(failure = Failure("$title failed", msg, repair)) }
            } finally {
                monitor.cancel()
                if (job === me) { // only the current job may tear down shared state
                    getApplication<Application>().stopService(svc)
                    tripo = null
                    hunyuan = null
                }
                System.gc()
            }
        }
        job = self
    }

    private fun patchPeak(m: Model, peak: Int) {
        val f = File(m.dir, "meta.json")
        f.writeText(JSONObject(f.readText()).put("peakPssMb", peak).toString(2))
    }

    private suspend fun blender(script: String, args: List<String>, report: Report): BlenderResult =
        runner.run(script, args, s.threadCount()) { report.line(it) }

    /** fine: Hunyuan meshes (~246k faces at 256³) carry far more detail than TripoSR's; the 0.008 voxel + 4 smoothing
     *  defaults (tuned for TripoSR) melt goggles/face into a blob (48k faces), so cap them for Hunyuan characters. */
    private fun refineArgs(name: String, fine: Boolean = false) = buildList {
        val voxel = if (fine) minOf(s.refineVoxel, 0.004f) else s.refineVoxel
        val smooth = if (fine) minOf(s.refineSmooth, 1) else s.refineSmooth
        addAll(listOf("--in", "/opt/job/input.glb", "--name", name,
            "--height", s.refineHeight.toString(), "--voxel", voxel.toString(),
            "--smooth", smooth.toString(), "--decimate", s.refineDecimate.toString()))
        if (!s.vertexColors) add("--no-colors")
        if (s.refineRig) add("--rig")
        if (s.vertexColors) addAll(listOf("--texture", "1024")) // UV texture for engines that ignore vertex colours
        if (s.saveBlend) add("--blend")
    }

    private fun saveBlender(
        b: BlenderResult, name: String, source: Source, extraTimings: Map<String, Long> = emptyMap(),
        thumb: Bitmap? = null, thumbFile: File? = null, script: String? = null, detail: String = "",
    ): Model {
        val i = b.info
        return library.add(
            name = i.optString("name", name).ifBlank { name }, source = source, writeGlb = { b.glb.copyTo(it, overwrite = true) },
            vertices = i.optInt("vertices"), faces = i.optInt("triangles"), bones = i.optJSONObject("rig")?.optInt("bones") ?: 0,
            timings = extraTimings + ("blender" to (b.seconds * 1000).toLong()), peakMemMb = 0, detail = detail,
            // Blender's own 3/4 render beats a copied photo thumbnail; fall back when postprocess didn't run.
            thumbnail = thumb.takeIf { b.thumb == null }, thumbnailFrom = b.thumb ?: thumbFile, blend = b.blend, script = script,
            extra = i, quality = b.quality?.optJSONObject("quality"),
        )
    }

    private fun tripoSR(bmp: Bitmap, report: Report): Pair<TripoSR.Result, TripoSR.Options> {
        val w = bmp.width
        val h = bmp.height
        val rgba = rgbaOf(bmp)
        val opt = TripoSR.Options().apply {
            resolution = s.resolution
            removeBackground = s.removeBackground
            vertexColors = s.vertexColors
            foregroundRatio = s.foregroundRatio
            threads = s.threadCount()
        }
        val pipe = TripoSR(models.dir).also { tripo = it }
        val res = pipe.run(rgba, w, h, opt) { stage, f -> report.stage(STAGES[stage] ?: stage.name, if (f > 0f && f < 1f) f else null) }
        return res to opt
    }

    /** Photo → shape with Hunyuan3D-2mini; background removal reuses TripoSR's u2net code with the pack's own u2net.onnx. */
    private fun hunyuan3d(bmp: Bitmap, report: Report, mv: Boolean = false, views: Map<Int, Bitmap> = emptyMap()): Pair<TripoSR.Result, TripoSR.Options> {
        val pack = if (mv) hunyuanMvPack else hunyuanPack
        val w = bmp.width
        val h = bmp.height
        var rgba = rgbaOf(bmp)
        // fast: 4 threads, the phone's big cores; 8 threads made the fast cores wait for the little ones
        val opt = TripoSR.Options().apply { threads = if (s.hunyuanFast) s.threadCount().coerceAtMost(4) else s.threadCount(); resolution = s.hunyuanOctree }
        val res = TripoSR.Result()
        val tp = TripoSR(pack.dir).also { tripo = it } // only its u2net background removal, shipped in the Hunyuan pack
        if (s.removeBackground && (3 until rgba.size step 4).none { rgba[it] < 255 }) {
            report.stage("Removing background", null)
            rgba = tp.removeBackground(rgba, w, h, opt.threads)
        }
        val size = IntArray(1)
        res.foreground = com.smitnk.img23d.core.ImageOps.resizeForeground(rgba, w, h, s.foregroundRatio, size)
        res.foregroundSize = size[0]
        res.preprocessed = com.smitnk.img23d.core.ImageOps.resize(
            com.smitnk.img23d.core.ImageOps.compositeGray(res.foreground, size[0] * size[0]), size[0], size[0], 3, TripoSR.IMAGE_SIZE, TripoSR.IMAGE_SIZE)
        System.setProperty("hunyuan.arena", "false") // the ORT memory pool force-closed an 8 GB phone even for the shape steps only
        val hs = HunyuanShape.fromInfo(pack.dir, File(pack.dir, "hunyuan_info.json").readText(), opt.threads).also { it.fast = s.hunyuanFast; hunyuan = it }
        // extra views (2mv): each gets the same background removal; the engine wants them in view order, front first
        val extra = views.toSortedMap().map { (v, b) ->
            var px = rgbaOf(b)
            if (s.removeBackground && (3 until px.size step 4).none { px[it] < 255 }) {
                report.stage("Removing background", null)
                px = tp.removeBackground(px, b.width, b.height, opt.threads)
            }
            Triple(v, px, b)
        }
        viewCutouts = extra.associate { (v, px, b) -> v to cutoutBitmap(px, b.width, b.height) } // saved with the model for Hunyuan Paint
        res.mesh = hs.run((listOf(rgba) + extra.map { it.second }).toTypedArray(), (listOf(w) + extra.map { it.third.width }).toIntArray(),
            (listOf(h) + extra.map { it.third.height }).toIntArray(), (listOf(0) + extra.map { it.first }).toIntArray(), s.hunyuanOctree, System.nanoTime()) { stage, f -> report.stage(stage, if (f > 0f && f < 1f) f else null) }
        res.timingsMs.putAll(hs.timingsMs)
        return res to opt
    }

    private fun rgbaOf(bmp: Bitmap): IntArray {
        val argb = IntArray(bmp.width * bmp.height).also { bmp.getPixels(it, 0, bmp.width, 0, 0, bmp.width, bmp.height) }
        val alpha = bmp.hasAlpha()
        return IntArray(argb.size * 4).also { o ->
            for (i in argb.indices) {
                val p = argb[i]
                o[i * 4] = (p shr 16) and 255; o[i * 4 + 1] = (p shr 8) and 255; o[i * 4 + 2] = p and 255
                o[i * 4 + 3] = if (alpha) p ushr 24 else 255
            }
        }
    }

    private fun bitmapOf(rgba: IntArray, size: Int): Bitmap = Bitmap.createBitmap(
        IntArray(size * size) { i -> (rgba[i * 4 + 3] shl 24) or (rgba[i * 4] shl 16) or (rgba[i * 4 + 1] shl 8) or rgba[i * 4 + 2] },
        size, size, Bitmap.Config.ARGB_8888)

    private fun Bitmap.compressTo(f: File) = f.outputStream().use { compress(Bitmap.CompressFormat.PNG, 100, it) }

    /** The extra Hunyuan3D-2mv views (slot 1 left, 2 back, 3 right) with the background removed, saved by [savePhoto]. */
    @Volatile private var viewCutouts: Map<Int, Bitmap> = emptyMap()

    private fun cutoutBitmap(rgba: IntArray, w: Int, h: Int): Bitmap = Bitmap.createBitmap(
        IntArray(w * h) { i -> (rgba[i * 4 + 3] shl 24) or (rgba[i * 4] shl 16) or (rgba[i * 4 + 1] shl 8) or rgba[i * 4 + 2] }, w, h, Bitmap.Config.ARGB_8888)

    private fun savePhoto(m: Model, res: TripoSR.Result) {
        if (res.foreground != null) bitmapOf(res.foreground, res.foregroundSize).compressTo(File(m.dir, "photo.png"))
        val extra = viewCutouts
        viewCutouts = emptyMap()
        extra.forEach { (slot, bmp) -> Model.PHOTO_FILES.getOrNull(slot)?.let { bmp.compressTo(File(m.dir, it.second)) } }
    }

    private val BUSY_MSG = "Another job is still running or stopping. Try again in a moment."

    private fun fail(title: String, msg: String) = _state.update { it.copy(failure = Failure(title, msg)) }

    private fun decode(uri: Uri): Bitmap {
        val cr = getApplication<Application>().contentResolver
        // shortcut: inputs are capped at MAX_SIDE px to bound heap use; TripoSR itself only sees 512x512.
        return if (Build.VERSION.SDK_INT >= 28) {
            ImageDecoder.decodeBitmap(ImageDecoder.createSource(cr, uri)) { d, info, _ ->
                d.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                val sz = info.size
                val scale = MAX_SIDE.toFloat() / maxOf(sz.width, sz.height)
                if (scale < 1f) d.setTargetSize((sz.width * scale).toInt().coerceAtLeast(1), (sz.height * scale).toInt().coerceAtLeast(1))
            }
        } else {
            val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            cr.openInputStream(uri).use { BitmapFactory.decodeStream(it, null, bounds) }
            var sample = 1
            while (maxOf(bounds.outWidth, bounds.outHeight) / sample > MAX_SIDE) sample *= 2
            cr.openInputStream(uri).use { BitmapFactory.decodeStream(it, null, BitmapFactory.Options().apply { inSampleSize = sample }) }
                ?: error("Unsupported image")
        }
    }

    private fun previewBitmap(img: FloatArray): Bitmap {
        val sz = TripoSR.IMAGE_SIZE
        val px = IntArray(sz * sz) { i ->
            val r = (img[i * 3] * 255f).toInt().coerceIn(0, 255)
            val g = (img[i * 3 + 1] * 255f).toInt().coerceIn(0, 255)
            val b = (img[i * 3 + 2] * 255f).toInt().coerceIn(0, 255)
            (255 shl 24) or (r shl 16) or (g shl 8) or b
        }
        return Bitmap.createBitmap(px, sz, sz, Bitmap.Config.ARGB_8888)
    }

    override fun onCleared() = cancel()

    companion object {
        const val MAX_SIDE = 1536
        val PAINT_VIEWS = listOf("back", "left", "right")
        const val PAINT_STRENGTH = 0.35f // how far the AI may move from the model's own colours (texgen CI checks this value)
        val STAGES = mapOf(
            TripoSR.Stage.BACKGROUND to "Removing background",
            TripoSR.Stage.PREPROCESS to "Preparing image",
            TripoSR.Stage.ENCODER_LOAD to "Loading TripoSR weights",
            TripoSR.Stage.ENCODER to "Running TripoSR network",
            TripoSR.Stage.FIELD to "Evaluating density field",
            TripoSR.Stage.MARCHING_CUBES to "Marching cubes",
            TripoSR.Stage.COLORS to "Sampling vertex colours",
            TripoSR.Stage.DONE to "Saving",
        )
    }
}
