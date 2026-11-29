package com.smitnk.img23d.viewer

import android.annotation.SuppressLint
import android.content.Context
import android.opengl.GLES30
import android.opengl.GLSurfaceView
import android.opengl.Matrix
import android.view.MotionEvent
import android.view.ViewConfiguration
import android.view.ScaleGestureDetector
import java.nio.ByteBuffer
import java.nio.ByteOrder
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10

/**
 * Orbit viewer for generated GLBs: 1 finger rotates, pinch zooms, 2 fingers pan, double-tap resets.
 *
 * Parts editor extras (all off by default, so the plain viewer behaves exactly as before): [faceOverlay] + [setFaceColors] tint
 * individual triangles, [picker] + [onPick] report which triangle a tap hit, and [brushMode] turns a 1-finger drag into a brush
 * (2 fingers then orbit + zoom) that reports the visible triangles under the finger through [onBrush].
 */
@SuppressLint("ViewConstructor", "ClickableViewAccessibility")
class ModelView(context: Context) : GLSurfaceView(context) {
    private val renderer = MeshRenderer()
    private var lastX = 0f
    private var lastY = 0f
    private var lastTap = 0L
    private val slop = ViewConfiguration.get(context).scaledTouchSlop
    private var downX = 0f
    private var downY = 0f
    private var downTime = 0L
    private var moved = false
    private var maxPointers = 0
    private var stroking = false
    private val scaleDetector = ScaleGestureDetector(context, object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
        override fun onScale(d: ScaleGestureDetector): Boolean {
            renderer.distance = (renderer.distance / d.scaleFactor).coerceIn(0.6f, 8f)
            requestRender()
            return true
        }
    })

    /** Triangle picking structure for the loaded mesh; build it off the main thread (see [MeshPicker]) and set it here. */
    @Volatile var picker: MeshPicker? = null
    /** A tap (no drag) landed here: the closest triangle under the finger, or null when it hit the background. Needs [picker]. */
    var onPick: ((MeshPicker.Hit?) -> Unit)? = null
    /** 1-finger drag paints with the brush instead of orbiting. Needs [picker]. */
    var brushMode = false
    var brushRadiusPx = 40f
    /** Visible triangle indices under the brush (a tap dabs once, a drag streams). [onBrushEnd] closes the stroke. */
    var onBrush: ((IntArray) -> Unit)? = null
    var onBrushEnd: (() -> Unit)? = null
    /** Finger position while brushing (view pixels), null when the stroke ends: draw a cursor ring from it. */
    var onBrushCursor: ((Float, Float) -> Unit)? = null
    var doubleTapReset = true

    /** Draw triangles individually so [setFaceColors] works. Set before [load]; costs 3x vertex memory. */
    var faceOverlay: Boolean
        get() = renderer.deindex
        set(v) { renderer.deindex = v }

    /** One ARGB per triangle (alpha = tint strength, 0 = untouched), or null to clear. Needs [faceOverlay]. */
    fun setFaceColors(colors: IntArray?) { renderer.overlay = colors; renderer.overlayVersion++; requestRender() }

    init {
        setEGLContextClientVersion(3)
        setEGLConfigChooser(8, 8, 8, 8, 16, 4)
        setRenderer(renderer)
        renderMode = RENDERMODE_WHEN_DIRTY
        contentDescription = "Interactive 3D model viewer"
    }

    /** Parse with [GltfMesh] off the main thread, then hand the result here. */
    fun load(mesh: GltfMesh, keepCamera: Boolean = false) {
        renderer.mesh = mesh
        if (keepCamera) requestRender() else resetCamera()
    }

    /** Slow turntable spin; pauses while the user is touching the model. */
    fun setAutoRotate(on: Boolean) {
        renderer.spin = on
        renderMode = if (on) RENDERMODE_CONTINUOUSLY else RENDERMODE_WHEN_DIRTY
    }

    fun resetCamera() {
        renderer.yaw = 30f; renderer.pitch = 15f; renderer.distance = 2.6f; renderer.panX = 0f; renderer.panY = 0f
        requestRender()
    }

    private fun brushAt(x: Float, y: Float) {
        val pk = picker ?: return
        val mvp = renderer.mvpNow(width, height) ?: return
        onBrushCursor?.invoke(x, y)
        val faces = pk.brush(mvp, width, height, x, y, brushRadiusPx)
        if (faces.isNotEmpty()) onBrush?.invoke(faces)
    }

    private fun endStroke() {
        if (stroking) { stroking = false; onBrushEnd?.invoke() }
    }

    override fun onTouchEvent(e: MotionEvent): Boolean {
        scaleDetector.onTouchEvent(e)
        renderer.touching = e.actionMasked != MotionEvent.ACTION_UP && e.actionMasked != MotionEvent.ACTION_CANCEL
        val x = (0 until e.pointerCount).map { e.getX(it) }.average().toFloat()
        val y = (0 until e.pointerCount).map { e.getY(it) }.average().toFloat()
        val brushing = brushMode && picker != null
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                val now = System.currentTimeMillis()
                if (doubleTapReset && now - lastTap < 300) resetCamera()
                lastTap = now
                lastX = x; lastY = y
                downX = x; downY = y; downTime = now; moved = false; maxPointers = 1
            }
            MotionEvent.ACTION_POINTER_DOWN -> {
                maxPointers = maxOf(maxPointers, e.pointerCount)
                if (stroking) endStroke() // a second finger means orbit / zoom, not paint
                onBrushCursor?.invoke(Float.NaN, Float.NaN)
                lastX = x; lastY = y
            }
            MotionEvent.ACTION_POINTER_UP -> { lastX = x; lastY = y }
            MotionEvent.ACTION_MOVE -> {
                val dx = x - lastX
                val dy = y - lastY
                if (!moved && (x - downX) * (x - downX) + (y - downY) * (y - downY) > slop * slop) moved = true
                if (e.pointerCount == 1 && brushing) {
                    if (moved) {
                        if (!stroking) { stroking = true; brushAt(downX, downY) }
                        brushAt(e.x, e.y)
                    }
                } else if (e.pointerCount == 1) {
                    renderer.yaw += dx * 0.4f
                    renderer.pitch = (renderer.pitch + dy * 0.4f).coerceIn(-89f, 89f)
                } else if (brushing) { // 2 fingers while brushing: orbit (pinch still zooms)
                    renderer.yaw += dx * 0.4f
                    renderer.pitch = (renderer.pitch + dy * 0.4f).coerceIn(-89f, 89f)
                } else if (!scaleDetector.isInProgress || e.pointerCount >= 2) {
                    val k = renderer.distance / height
                    renderer.panX += dx * k
                    renderer.panY -= dy * k
                }
                lastX = x; lastY = y
                requestRender()
            }
            MotionEvent.ACTION_UP -> {
                val tap = !moved && maxPointers == 1 && System.currentTimeMillis() - downTime < 500
                if (stroking) endStroke()
                else if (tap && brushing) { brushAt(e.x, e.y); onBrushEnd?.invoke() }
                else if (tap && onPick != null) {
                    val pk = picker
                    val mvp = renderer.mvpNow(width, height)
                    onPick?.invoke(if (pk != null && mvp != null) pk.pick(mvp, width, height, e.x, e.y) else null)
                }
                onBrushCursor?.invoke(Float.NaN, Float.NaN)
            }
            MotionEvent.ACTION_CANCEL -> { endStroke(); onBrushCursor?.invoke(Float.NaN, Float.NaN) }
        }
        parent?.requestDisallowInterceptTouchEvent(true)
        return true
    }
}

private class MeshRenderer : GLSurfaceView.Renderer {
    @Volatile var yaw = 30f
    @Volatile var pitch = 15f
    @Volatile var distance = 2.6f
    @Volatile var panX = 0f
    @Volatile var panY = 0f
    @Volatile var spin = false
    @Volatile var touching = false
    /** Per-triangle tint (ARGB per face); needs [deindex]. */
    @Volatile var deindex = false
    @Volatile var overlay: IntArray? = null
    @Volatile var overlayVersion = 0
    private var uploadedOverlay = -1
    private var overlayBuf = 0
    private var overlayBytes: java.nio.ByteBuffer? = null
    private var drawArrays = false
    private var faceTotal = 0
    @Volatile private var modelM: FloatArray? = null

    // Uploaded lazily on the GL thread: data set before the EGL context exists (or after a context loss) must survive.
    @Volatile var mesh: GltfMesh? = null
    private var uploaded: GltfMesh? = null
    private var program = 0
    private var vao = 0
    private val buffers = ArrayList<Int>() // VBOs/IBO of the uploaded mesh, freed on the next upload (live previews reload often)
    private var indexCount = 0
    private val proj = FloatArray(16)
    private val view = FloatArray(16)
    private val model = FloatArray(16)
    private val mvp = FloatArray(16)
    private val mv = FloatArray(16)

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        GLES30.glClearColor(0.06f, 0.09f, 0.16f, 1f)
        GLES30.glEnable(GLES30.GL_DEPTH_TEST)
        program = link(VS, FS)
        vao = 0
        buffers.clear() // the old context took its buffers with it
        uploaded = null
        overlayBuf = 0; overlayBytes = null; uploadedOverlay = -1
    }

    private fun upload(r: GltfMesh) {
        if (vao != 0) GLES30.glDeleteVertexArrays(1, intArrayOf(vao), 0)
        if (buffers.isNotEmpty()) GLES30.glDeleteBuffers(buffers.size, buffers.toIntArray(), 0)
        buffers.clear()
        val p = r.positions
        val lo = FloatArray(3) { Float.MAX_VALUE }
        val hi = FloatArray(3) { -Float.MAX_VALUE }
        for (i in p.indices) { lo[i % 3] = minOf(lo[i % 3], p[i]); hi[i % 3] = maxOf(hi[i % 3], p[i]) }
        val ext = (0..2).maxOf { hi[it] - lo[it] }.coerceAtLeast(1e-6f)
        Matrix.setIdentityM(model, 0)
        Matrix.scaleM(model, 0, 1.6f / ext, 1.6f / ext, 1.6f / ext)
        Matrix.translateM(model, 0, -(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -(lo[2] + hi[2]) / 2)
        modelM = model.copyOf()

        val ids = IntArray(1)
        GLES30.glGenVertexArrays(1, ids, 0); vao = ids[0]
        GLES30.glBindVertexArray(vao)
        drawArrays = deindex
        overlayBuf = 0; overlayBytes = null; uploadedOverlay = -1
        if (deindex) {
            // one private vertex per triangle corner, so every triangle can carry its own overlay colour
            val n = r.indices.size / 3 * 3
            fun flat(src: FloatArray) = FloatArray(n * 3).also { o -> for (i in 0 until n) { val v = r.indices[i] * 3; o[i * 3] = src[v]; o[i * 3 + 1] = src[v + 1]; o[i * 3 + 2] = src[v + 2] } }
            attrib(0, flat(p)); attrib(1, flat(r.normals)); attrib(2, flat(r.colors))
            val ob = IntArray(1)
            GLES30.glGenBuffers(1, ob, 0)
            overlayBuf = ob[0]; buffers += ob[0]
            val bytes = ByteBuffer.allocateDirect(n * 4).order(ByteOrder.nativeOrder())
            overlayBytes = bytes
            GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, ob[0])
            GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, n * 4, bytes, GLES30.GL_DYNAMIC_DRAW)
            GLES30.glEnableVertexAttribArray(3)
            GLES30.glVertexAttribPointer(3, 4, GLES30.GL_UNSIGNED_BYTE, true, 0, 0)
            GLES30.glBindVertexArray(0)
            indexCount = n
            faceTotal = n / 3
            return
        }
        attrib(0, p); attrib(1, r.normals); attrib(2, r.colors)
        val ibo = IntArray(1)
        GLES30.glGenBuffers(1, ibo, 0)
        buffers += ibo[0]
        GLES30.glBindBuffer(GLES30.GL_ELEMENT_ARRAY_BUFFER, ibo[0])
        val ib = ByteBuffer.allocateDirect(r.indices.size * 4).order(ByteOrder.nativeOrder()).asIntBuffer().put(r.indices).position(0)
        GLES30.glBufferData(GLES30.GL_ELEMENT_ARRAY_BUFFER, r.indices.size * 4, ib, GLES30.GL_STATIC_DRAW)
        GLES30.glBindVertexArray(0)
        indexCount = r.indices.size
    }

    private fun syncOverlay() {
        val bytes = overlayBytes ?: return
        val ver = overlayVersion
        if (ver == uploadedOverlay) return
        uploadedOverlay = ver
        val o = overlay
        bytes.clear()
        for (f in 0 until faceTotal) {
            val c = o?.getOrNull(f) ?: 0
            val r = (c shr 16).toByte(); val g = (c shr 8).toByte(); val b = c.toByte(); val a = (c ushr 24).toByte()
            repeat(3) { bytes.put(r).put(g).put(b).put(a) }
        }
        bytes.position(0)
        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, overlayBuf)
        GLES30.glBufferSubData(GLES30.GL_ARRAY_BUFFER, 0, faceTotal * 12, bytes)
    }

    /** model-view-projection for the current camera, safe to call from the UI thread (null until the mesh has been uploaded). */
    fun mvpNow(w: Int, h: Int): FloatArray? {
        val md = modelM ?: return null
        if (w <= 0 || h <= 0) return null
        val pr = FloatArray(16); Matrix.perspectiveM(pr, 0, 40f, w.toFloat() / h, 0.05f, 50f)
        val vw = cameraView()
        val m = FloatArray(16); Matrix.multiplyMM(m, 0, vw, 0, md, 0)
        val out = FloatArray(16); Matrix.multiplyMM(out, 0, pr, 0, m, 0)
        return out
    }

    private fun cameraView(): FloatArray {
        val yr = Math.toRadians(yaw.toDouble())
        val pr = Math.toRadians(pitch.toDouble())
        val ex = (distance * Math.cos(pr) * Math.sin(yr)).toFloat()
        val ey = (distance * Math.sin(pr)).toFloat()
        val ez = (distance * Math.cos(pr) * Math.cos(yr)).toFloat()
        val view = FloatArray(16)
        Matrix.setLookAtM(view, 0, ex, ey, ez, 0f, 0f, 0f, 0f, 1f, 0f)
        val pan = FloatArray(16).also { Matrix.setIdentityM(it, 0); Matrix.translateM(it, 0, panX, panY, 0f) }
        val v2 = FloatArray(16)
        Matrix.multiplyMM(v2, 0, pan, 0, view, 0)
        return v2
    }

    private fun attrib(loc: Int, data: FloatArray) {
        val b = IntArray(1)
        GLES30.glGenBuffers(1, b, 0)
        buffers += b[0]
        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, b[0])
        val fb = ByteBuffer.allocateDirect(data.size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer().put(data).position(0)
        GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, data.size * 4, fb, GLES30.GL_STATIC_DRAW)
        GLES30.glEnableVertexAttribArray(loc)
        GLES30.glVertexAttribPointer(loc, 3, GLES30.GL_FLOAT, false, 0, 0)
    }

    override fun onSurfaceChanged(gl: GL10?, w: Int, h: Int) {
        GLES30.glViewport(0, 0, w, h)
        Matrix.perspectiveM(proj, 0, 40f, w.toFloat() / h.coerceAtLeast(1), 0.05f, 50f)
    }

    override fun onDrawFrame(gl: GL10?) {
        GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT or GLES30.GL_DEPTH_BUFFER_BIT)
        val m = mesh
        if (m != null && (m !== uploaded || deindex != drawArrays)) { upload(m); uploaded = m }
        if (uploaded == null) return
        if (spin && !touching) yaw += 0.35f
        val v2 = cameraView()
        Matrix.multiplyMM(mv, 0, v2, 0, model, 0)
        Matrix.multiplyMM(mvp, 0, proj, 0, mv, 0)
        GLES30.glUseProgram(program)
        GLES30.glUniformMatrix4fv(GLES30.glGetUniformLocation(program, "uMvp"), 1, false, mvp, 0)
        GLES30.glUniformMatrix4fv(GLES30.glGetUniformLocation(program, "uMv"), 1, false, mv, 0)
        GLES30.glBindVertexArray(vao)
        if (drawArrays) {
            syncOverlay()
            GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, indexCount)
        } else {
            GLES30.glVertexAttrib4f(3, 0f, 0f, 0f, 0f) // no overlay: attribute 3 is a constant "no tint"
            GLES30.glDrawElements(GLES30.GL_TRIANGLES, indexCount, GLES30.GL_UNSIGNED_INT, 0)
        }
        GLES30.glBindVertexArray(0)
    }

    private fun link(vs: String, fs: String): Int {
        fun compile(type: Int, src: String) = GLES30.glCreateShader(type).also {
            GLES30.glShaderSource(it, src); GLES30.glCompileShader(it)
            val ok = IntArray(1); GLES30.glGetShaderiv(it, GLES30.GL_COMPILE_STATUS, ok, 0)
            check(ok[0] != 0) { GLES30.glGetShaderInfoLog(it) }
        }
        return GLES30.glCreateProgram().also {
            GLES30.glAttachShader(it, compile(GLES30.GL_VERTEX_SHADER, vs))
            GLES30.glAttachShader(it, compile(GLES30.GL_FRAGMENT_SHADER, fs))
            GLES30.glLinkProgram(it)
        }
    }

    companion object {
        private const val VS = """#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNormal;
layout(location=2) in vec3 aColor;
layout(location=3) in vec4 aOver; // parts editor tint: rgb + strength (0 = none)
uniform mat4 uMvp;
uniform mat4 uMv;
out vec3 vNormal;
out vec3 vColor;
void main() {
  // model matrix is uniform scale + translate, so mat3(uMv) is fine for normals after normalize
  vNormal = normalize(mat3(uMv) * aNormal);
  vColor = mix(aColor, aOver.rgb, aOver.a);
  gl_Position = uMvp * vec4(aPos, 1.0);
}"""
        private const val FS = """#version 300 es
precision mediump float;
in vec3 vNormal;
in vec3 vColor;
out vec4 frag;
void main() {
  vec3 n = normalize(vNormal);
  float d = abs(n.z);           // two-sided headlight
  float rim = pow(1.0 - d, 3.0) * 0.15;
  vec3 c = vColor * (0.35 + 0.65 * d) + rim;
  frag = vec4(pow(c, vec3(1.0 / 1.1)), 1.0);
}"""
    }
}
