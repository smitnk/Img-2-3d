package com.smitnk.img23d.body

import android.content.Context
import com.smitnk.img23d.BuildConfig
import com.smitnk.img23d.blender.BlenderRuntime
import com.smitnk.img23d.blender.download
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File
import java.io.IOException

sealed interface PackStatus {
    data object NotInstalled : PackStatus
    data class Downloading(val done: Long, val total: Long) : PackStatus
    data object Ready : PackStatus
    data class Failed(val message: String) : PackStatus
}

/**
 * A downloadable asset pack published as a GitHub release: [infoName] lists every file with bytes + sha256, files are
 * verified after download, and a ".ready" copy of the info marks a complete install of at least [requiredVersion].
 */
open class AssetPack(val dir: File, private val baseUrl: String, val infoName: String, private val requiredVersion: Int,
                     private val mustExist: String) {
    private val info = File(dir, infoName)
    private val ready = File(dir, ".ready")

    init { dir.mkdirs() }

    fun isReady() = ready.isFile && File(dir, mustExist).isFile &&
        runCatching { JSONObject(ready.readText()).optInt("version") >= requiredVersion }.getOrDefault(false)

    /** An older pack is installed. */
    fun needsUpdate() = ready.isFile && !isReady()

    /**
     * Changed files go to dir/.staging first and are verified there; the old pack (and its .ready) stays usable until
     * everything is downloaded and verified. Only then is .ready removed, the files swapped in, and .ready written last.
     */
    suspend fun install(onStatus: (PackStatus) -> Unit) = withContext(Dispatchers.IO) {
        val stage = File(dir, STAGING).apply { mkdirs() }
        val stagedInfo = File(stage, infoName)
        download(baseUrl + infoName, stagedInfo, null) { _, _ -> }
        val files = JSONObject(stagedInfo.readText()).getJSONObject("files")
        val total = files.keys().asSequence().sumOf { files.getJSONObject(it).getLong("bytes") }
        var before = 0L
        val fresh = mutableListOf<String>()
        for (name in files.keys()) {
            val meta = files.getJSONObject(name)
            require(name.matches(Regex("[A-Za-z0-9_.-]+"))) { "Bad file name in pack info: $name" } // trust boundary
            val bytes = meta.getLong("bytes")
            val sha = meta.getString("sha256")
            val live = File(dir, name)
            if (live.length() != bytes || BlenderRuntime.sha256(live) != sha) {
                val staged = File(stage, name)
                if (staged.length() != bytes || BlenderRuntime.sha256(staged) != sha) {
                    download(baseUrl + name, staged, bytes) { d, _ -> onStatus(PackStatus.Downloading(before + d, total)) }
                    if (BlenderRuntime.sha256(staged) != sha) {
                        staged.delete()
                        throw IOException("Checksum mismatch for $name; deleted, please retry")
                    }
                }
                fresh += name
            }
            before += bytes
        }
        // everything is downloaded and verified: swap in (the old pack stops being ready only now)
        ready.delete()
        for (name in fresh) {
            val live = File(dir, name)
            live.delete()
            if (!File(stage, name).renameTo(live)) throw IOException("Cannot move $name into place")
        }
        info.delete()
        if (!stagedInfo.renameTo(info)) throw IOException("Cannot move $infoName into place")
        // drop leftovers of an older pack version (old model files, unpacked script folders, staging) so they don't waste space or go stale
        val keep = files.keys().asSequence().toSet() + setOf(info.name, ready.name)
        dir.listFiles()?.filter { it.name !in keep }?.forEach { it.deleteRecursively() }
        ready.writeText(info.readText())
        onStatus(PackStatus.Ready)
    }

    companion object { const val STAGING = ".staging" }

    fun uninstall() = dir.deleteRecursively().also { dir.mkdirs() }
}

/** Body Creator assets (MakeHuman base mesh, morph targets, skeleton, weights; CC0), release body-assets-v1 (body.yml). */
class BodyPack(context: Context) : AssetPack(File(context.filesDir, "bodypack"), BuildConfig.BODY_BASE_URL, "body_info.json",
    REQUIRED_VERSION, "body.npz") {
    companion object { const val REQUIRED_VERSION = 5 } // v2: hair/clothes/skins, v3: style morphs, v4: chibi/SD + toon eyes, v5: toon head shapes
}

/** On-device texture painter (LCM Dreamshaper v7 ONNX, ~1 GB), release texgen-v1 (texgen.yml). */
class TexPack(context: Context) : AssetPack(File(context.filesDir, "texgen"), BuildConfig.TEXGEN_BASE_URL, "texgen_info.json",
    1, "prompts.bin") {
    val unet: String get() = runCatching { JSONObject(File(dir, "texgen_info.json").readText()).getString("unet") }.getOrDefault("unet_q.onnx")
}

/** Hunyuan3D-2mini Turbo shape generator (ONNX int8/4-bit, Tencent Hunyuan 3D 2.0 Community License), release hunyuan-v1. */
class HunyuanPack(context: Context) : AssetPack(File(context.filesDir, "hunyuan"), BuildConfig.HUNYUAN_BASE_URL, "hunyuan_info.json",
    3, "u2net.onnx") // v2: own u2net (no TripoSR pack needed), v3: encoder attention 4 heads at a time (phone RAM)

/** Hunyuan3D-2mv Turbo: the multi-view model (front + optional left / back / right), same parts as 2mini, release hunyuanmv-v1. */
/** CurioMesh quad retopology add-on (GPL-3) with its linux-aarch64 core, for Smart Mesh; release curiomesh-v1. */
class CurioPack(context: Context) : AssetPack(File(context.filesDir, "curiomesh"), BuildConfig.CURIO_BASE_URL, "curiomesh_info.json",
    1, "curiomesh.zip")

/** UniRig on the phone (ONNX skeleton + skin models ~GB, onnxruntime/scipy libs, MIT), for Rig with UniRig; release unirig-v1 (unirig-pack.yml). */
class UnirigPack(context: Context) : AssetPack(File(context.filesDir, "unirig"), BuildConfig.UNIRIG_BASE_URL, "unirig_info.json",
    6, "unirig_py.zip") // v2: weights as external data (.onnx.data), skin network in three graphs, v3: skeleton in-process + file-backed decoder, v4: int8 skeleton decoder + 8 beams (phone RAM), v5: 16384 skin samples (phone RAM), v6: skeleton KV cache without per-step full copies + fixed malloc mmap threshold (phone RAM)

/** Hunyuan3D-2 Paint (turbo, int8 ONNX; Tencent Hunyuan 3D 2.0 Community License) for all-sides texturing, release hunyuanpaint-v1. */
class HunyuanPaintPack(context: Context) : AssetPack(File(context.filesDir, "hunyuanpaint"), BuildConfig.HUNYUANPAINT_BASE_URL, "hunyuanpaint_info.json",
    3, "hunyuanpaint_py.zip") // v2: --steps / --guidance in the scripts, v3: auto big-core threads + pinning, no nice, --ref-views, triangle count in stats

/**
 * P3-SAM part segmentation (Tencent Hunyuan3D-Part, ONNX fp32 + numpy / scipy / onnxruntime libs), for Auto Split into parts,
 * release p3sam-v1 (p3sam-pack.yml). Tencent Hunyuan3D-Part licence: not for the EU, UK or South Korea.
 */
class P3samPack(context: Context) : AssetPack(File(context.filesDir, "p3sam"), BuildConfig.P3SAM_BASE_URL, "p3sam_info.json",
    2, "p3sam_py.zip") // v2: interactive Select parts (p3sam_interactive.py: encode / prompt / split); Auto Split works with v1 and v2

class HunyuanMvPack(context: Context) : AssetPack(File(context.filesDir, "hunyuanmv"), BuildConfig.HUNYUANMV_BASE_URL, "hunyuan_info.json",
    1, "u2net.onnx")

/** Photo enhance: Real-ESRGAN x4plus-anime for ncnn (.param + .bin, ~9 MB, BSD-3), release esrgan-v1 (esrgan-pack.yml). */
class EsrganPack(context: Context) : AssetPack(File(context.filesDir, "esrgan"), BuildConfig.ESRGAN_BASE_URL, "esrgan_info.json",
    1, "realesrgan-x4plus-anime.bin")

/** One wearable or look from the pack's assets.json (MakeHuman system assets). */
data class BodyAsset(val kind: String, val name: String, val label: String, val thumb: File?)

/** Catalog of the installed pack, by kind: hair, eyebrows, eyelashes, clothes, skins, eyes. Empty for an old pack. */
fun BodyPack.catalog(): Map<String, List<BodyAsset>> {
    val f = File(dir, "assets.json")
    if (!f.isFile) return emptyMap()
    val j = JSONObject(f.readText())
    return j.keys().asSequence().associateWith { kind ->
        val a = j.getJSONArray(kind)
        (0 until a.length()).map { i ->
            val o = a.getJSONObject(i)
            BodyAsset(kind, o.getString("name"), o.optString("label", o.getString("name")),
                o.optString("thumb", "").takeIf { it.isNotBlank() && it != "null" }?.let { File(dir, it) }?.takeIf { it.isFile })
        }
    }
}
