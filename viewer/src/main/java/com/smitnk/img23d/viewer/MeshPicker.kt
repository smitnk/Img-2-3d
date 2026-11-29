package com.smitnk.img23d.viewer

import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * CPU picking on a triangle soup (positions + triangle indices, as in [GltfMesh]): closest-hit ray cast through a BVH
 * (200k triangles build in well under a second) and a screen-space brush that finds the visible triangles under a circle.
 * Plain Kotlin (no android.*), so it runs in JVM unit tests. Triangle index = index / 3, the same face index the P3-SAM scripts use.
 */
class MeshPicker(private val pos: FloatArray, private val idx: IntArray) {
    class Hit(val face: Int, val t: Float, val x: Float, val y: Float, val z: Float)

    val faceCount = idx.size / 3

    // BVH: node i has bounds bb[6i..6i+5] (min xyz, max xyz); inner nodes have left = i + 1 and right = right[i]; leaves hold order[start[i] until start[i] + count[i]].
    private val order = IntArray(faceCount) { it }
    private var bb = FloatArray(0)
    private var right = IntArray(0)
    private var start = IntArray(0)
    private var count = IntArray(0)
    private var nodes = 0
    /** Triangle centroids (x, y, z per face), also used by the brush. */
    val centroids = FloatArray(faceCount * 3)

    init {
        for (f in 0 until faceCount) {
            val a = idx[f * 3] * 3; val b = idx[f * 3 + 1] * 3; val c = idx[f * 3 + 2] * 3
            for (k in 0..2) centroids[f * 3 + k] = (pos[a + k] + pos[b + k] + pos[c + k]) / 3f
        }
        build()
    }

    private fun build() {
        val cap = faceCount + 1 // a tree with leaves of >= 2 triangles has < faceCount nodes
        bb = FloatArray(cap * 6); right = IntArray(cap); start = IntArray(cap); count = IntArray(cap)
        if (faceCount == 0) return
        // explicit stack of (parent whose `right` to fix, lo, hi); nodes are created in depth-first order so the left child is always node + 1
        val st = IntArray(3 * 128); var sp = 0
        fun push(parentToFix: Int, lo: Int, hi: Int) { st[sp++] = parentToFix; st[sp++] = lo; st[sp++] = hi }
        push(-1, 0, faceCount)
        while (sp > 0) {
            val hi = st[--sp]; val lo = st[--sp]; val fix = st[--sp]
            val n = nodes++
            if (fix >= 0) right[fix] = n
            bounds(n, lo, hi)
            if (hi - lo <= LEAF) { start[n] = lo; count[n] = hi - lo; continue }
            // split on the longest axis of the centroid bounds at the median
            val cmin = FloatArray(3) { Float.MAX_VALUE }; val cmax = FloatArray(3) { -Float.MAX_VALUE }
            for (i in lo until hi) { val f = order[i]; for (k in 0..2) { val v = centroids[f * 3 + k]; if (v < cmin[k]) cmin[k] = v; if (v > cmax[k]) cmax[k] = v } }
            var axis = 0
            for (k in 1..2) if (cmax[k] - cmin[k] > cmax[axis] - cmin[axis]) axis = k
            val mid = (lo + hi) ushr 1
            select(lo, hi - 1, mid, axis)
            count[n] = 0
            // left must be node n + 1: push right first (popped second), then left
            push(n, mid, hi)
            push(-1, lo, mid)
        }
    }

    private fun bounds(n: Int, lo: Int, hi: Int) {
        var x0 = Float.MAX_VALUE; var y0 = x0; var z0 = x0; var x1 = -Float.MAX_VALUE; var y1 = x1; var z1 = x1
        for (i in lo until hi) {
            val f = order[i]
            for (v in 0..2) {
                val p = idx[f * 3 + v] * 3
                val x = pos[p]; val y = pos[p + 1]; val z = pos[p + 2]
                if (x < x0) x0 = x; if (x > x1) x1 = x
                if (y < y0) y0 = y; if (y > y1) y1 = y
                if (z < z0) z0 = z; if (z > z1) z1 = z
            }
        }
        val o = n * 6
        bb[o] = x0; bb[o + 1] = y0; bb[o + 2] = z0; bb[o + 3] = x1; bb[o + 4] = y1; bb[o + 5] = z1
    }

    /** Quickselect: arrange order[lo..hi] so order[k] is the k-th smallest by centroid[axis]. */
    private fun select(loIn: Int, hiIn: Int, k: Int, axis: Int) {
        var lo = loIn; var hi = hiIn
        fun key(i: Int) = centroids[order[i] * 3 + axis]
        while (lo < hi) {
            val pivot = key((lo + hi) ushr 1)
            var i = lo; var j = hi
            while (i <= j) {
                while (key(i) < pivot) i++
                while (key(j) > pivot) j--
                if (i <= j) { val t = order[i]; order[i] = order[j]; order[j] = t; i++; j-- }
            }
            if (k <= j) hi = j else if (k >= i) lo = i else return
        }
    }

    /** Closest triangle hit by the ray (origin o, direction d; d need not be normalised, t is in units of d). Two-sided. */
    fun raycast(ox: Float, oy: Float, oz: Float, dx: Float, dy: Float, dz: Float, tMax: Float = Float.MAX_VALUE): Hit? {
        if (faceCount == 0) return null
        val ix = 1f / dx; val iy = 1f / dy; val iz = 1f / dz
        var best = tMax; var bestFace = -1
        val stack = IntArray(128); var sp = 0
        stack[sp++] = 0
        while (sp > 0) {
            val n = stack[--sp]
            if (!slab(n, ox, oy, oz, ix, iy, iz, best)) continue
            if (count[n] > 0) {
                for (i in start[n] until start[n] + count[n]) {
                    val f = order[i]
                    val t = triangle(f, ox, oy, oz, dx, dy, dz)
                    if (t > 0f && t < best) { best = t; bestFace = f }
                }
            } else { stack[sp++] = right[n]; stack[sp++] = n + 1 }
        }
        return if (bestFace < 0) null else Hit(bestFace, best, ox + dx * best, oy + dy * best, oz + dz * best)
    }

    private fun slab(n: Int, ox: Float, oy: Float, oz: Float, ix: Float, iy: Float, iz: Float, tMax: Float): Boolean {
        val o = n * 6
        var t0 = 0f; var t1 = tMax
        var a = (bb[o] - ox) * ix; var b = (bb[o + 3] - ox) * ix
        if (a > b) { val t = a; a = b; b = t }
        if (a.isNaN() || b.isNaN()) { if (ox < bb[o] || ox > bb[o + 3]) return false } else { t0 = max(t0, a); t1 = min(t1, b) }
        a = (bb[o + 1] - oy) * iy; b = (bb[o + 4] - oy) * iy
        if (a > b) { val t = a; a = b; b = t }
        if (a.isNaN() || b.isNaN()) { if (oy < bb[o + 1] || oy > bb[o + 4]) return false } else { t0 = max(t0, a); t1 = min(t1, b) }
        a = (bb[o + 2] - oz) * iz; b = (bb[o + 5] - oz) * iz
        if (a > b) { val t = a; a = b; b = t }
        if (a.isNaN() || b.isNaN()) { if (oz < bb[o + 2] || oz > bb[o + 5]) return false } else { t0 = max(t0, a); t1 = min(t1, b) }
        return t0 <= t1
    }

    /** Moller-Trumbore, two-sided; returns t or -1. */
    private fun triangle(f: Int, ox: Float, oy: Float, oz: Float, dx: Float, dy: Float, dz: Float): Float {
        val a = idx[f * 3] * 3; val b = idx[f * 3 + 1] * 3; val c = idx[f * 3 + 2] * 3
        val e1x = pos[b] - pos[a]; val e1y = pos[b + 1] - pos[a + 1]; val e1z = pos[b + 2] - pos[a + 2]
        val e2x = pos[c] - pos[a]; val e2y = pos[c + 1] - pos[a + 1]; val e2z = pos[c + 2] - pos[a + 2]
        val px = dy * e2z - dz * e2y; val py = dz * e2x - dx * e2z; val pz = dx * e2y - dy * e2x
        val det = e1x * px + e1y * py + e1z * pz
        if (abs(det) < 1e-20f) return -1f
        val inv = 1f / det
        val tx = ox - pos[a]; val ty = oy - pos[a + 1]; val tz = oz - pos[a + 2]
        val u = (tx * px + ty * py + tz * pz) * inv
        if (u < -1e-6f || u > 1f + 1e-6f) return -1f
        val qx = ty * e1z - tz * e1y; val qy = tz * e1x - tx * e1z; val qz = tx * e1y - ty * e1x
        val v = (dx * qx + dy * qy + dz * qz) * inv
        if (v < -1e-6f || u + v > 1f + 1e-6f) return -1f
        return (e2x * qx + e2y * qy + e2z * qz) * inv
    }

    /** Pixel (px, py) of a [w] x [h] viewport -> (eye, unit direction) in mesh space for the column-major [mvp] (mesh -> clip). */
    fun ray(mvp: FloatArray, w: Int, h: Int, px: Float, py: Float): FloatArray? = Mat4.invert(mvp)?.let { rayInv(it, w, h, px, py) }

    /** Same with a precomputed inverse. Returns [ox, oy, oz, dx, dy, dz]. */
    fun rayInv(inv: FloatArray, w: Int, h: Int, px: Float, py: Float): FloatArray {
        val nx = 2f * px / w - 1f; val ny = 1f - 2f * py / h
        val eye = Mat4.eye(inv)
        val far = Mat4.unproject(inv, nx, ny, 1f)
        var dx = far[0] - eye[0]; var dy = far[1] - eye[1]; var dz = far[2] - eye[2]
        val l = sqrt(dx * dx + dy * dy + dz * dz).takeIf { it > 1e-20f } ?: 1f
        dx /= l; dy /= l; dz /= l
        return floatArrayOf(eye[0], eye[1], eye[2], dx, dy, dz)
    }

    /** Tap: the closest triangle under pixel (px, py), or null. */
    fun pick(mvp: FloatArray, w: Int, h: Int, px: Float, py: Float): Hit? {
        val r = ray(mvp, w, h, px, py) ?: return null
        return raycast(r[0], r[1], r[2], r[3], r[4], r[5])
    }

    /**
     * Brush: the triangles under the disc of [radiusPx] around (cx, cy) that are visible from the camera (not hidden behind other
     * parts of the model). A coarse grid of rays finds the visible surface depth per cell; a triangle counts when its centroid projects
     * into the disc and sits at that depth (within a tolerance that grows with the cell's world size), plus every triangle a ray hit.
     */
    fun brush(mvp: FloatArray, w: Int, h: Int, cx: Float, cy: Float, radiusPx: Float): IntArray {
        val inv = Mat4.invert(mvp) ?: return IntArray(0)
        val eye = Mat4.eye(inv)
        val step = max(2f, radiusPx / 4f)
        val n = max(1, ceil(2f * radiusPx / step).toInt())
        val x0 = cx - radiusPx; val y0 = cy - radiusPx
        val depth = FloatArray(n * n) { Float.NaN }
        val out = HashSet<Int>()
        var cellWorldPerDepth = 0f // angular size of one cell
        for (j in 0 until n) for (i in 0 until n) {
            val px = x0 + (i + 0.5f) * step; val py = y0 + (j + 0.5f) * step
            if (px < 0f || py < 0f || px >= w || py >= h) continue
            val r = rayInv(inv, w, h, px, py)
            val hit = raycast(r[0], r[1], r[2], r[3], r[4], r[5]) ?: continue
            depth[j * n + i] = hit.t
            if ((px - cx) * (px - cx) + (py - cy) * (py - cy) <= radiusPx * radiusPx) out.add(hit.face)
            if (cellWorldPerDepth == 0f) {
                val r2 = rayInv(inv, w, h, px + step, py)
                val dot = (r[3] * r2[3] + r[4] * r2[4] + r[5] * r2[5]).coerceIn(-1f, 1f)
                cellWorldPerDepth = acos(dot)
            }
        }
        if (cellWorldPerDepth == 0f) return out.toIntArray().also { it.sort() }
        val r2 = radiusPx * radiusPx
        val c = centroids
        for (f in 0 until faceCount) {
            val x = c[f * 3]; val y = c[f * 3 + 1]; val z = c[f * 3 + 2]
            val cw = mvp[3] * x + mvp[7] * y + mvp[11] * z + mvp[15]
            if (cw <= 1e-6f) continue
            val sx = ((mvp[0] * x + mvp[4] * y + mvp[8] * z + mvp[12]) / cw * 0.5f + 0.5f) * w
            val sy = (1f - ((mvp[1] * x + mvp[5] * y + mvp[9] * z + mvp[13]) / cw * 0.5f + 0.5f)) * h
            val dx = sx - cx; val dy = sy - cy
            if (dx * dx + dy * dy > r2) continue
            val i = ((sx - x0) / step).toInt(); val j = ((sy - y0) / step).toInt()
            if (i !in 0 until n || j !in 0 until n) continue
            val d = depth[j * n + i]
            if (d.isNaN()) continue
            val ex = x - eye[0]; val ey = y - eye[1]; val ez = z - eye[2]
            val dist = sqrt(ex * ex + ey * ey + ez * ez)
            if (abs(dist - d) <= step * cellWorldPerDepth * d * 3f) out.add(f)
        }
        return out.toIntArray().also { it.sort() }
    }

    private companion object { const val LEAF = 4 }
}

/** Column-major 4x4 helpers (the layout of android.opengl.Matrix), plain Kotlin. */
object Mat4 {
    /** General inverse, or null when singular. */
    fun invert(m: FloatArray): FloatArray? {
        val a = DoubleArray(16) { m[it].toDouble() }
        val inv = DoubleArray(16)
        inv[0] = a[5] * a[10] * a[15] - a[5] * a[11] * a[14] - a[9] * a[6] * a[15] + a[9] * a[7] * a[14] + a[13] * a[6] * a[11] - a[13] * a[7] * a[10]
        inv[4] = -a[4] * a[10] * a[15] + a[4] * a[11] * a[14] + a[8] * a[6] * a[15] - a[8] * a[7] * a[14] - a[12] * a[6] * a[11] + a[12] * a[7] * a[10]
        inv[8] = a[4] * a[9] * a[15] - a[4] * a[11] * a[13] - a[8] * a[5] * a[15] + a[8] * a[7] * a[13] + a[12] * a[5] * a[11] - a[12] * a[7] * a[9]
        inv[12] = -a[4] * a[9] * a[14] + a[4] * a[10] * a[13] + a[8] * a[5] * a[14] - a[8] * a[6] * a[13] - a[12] * a[5] * a[10] + a[12] * a[6] * a[9]
        inv[1] = -a[1] * a[10] * a[15] + a[1] * a[11] * a[14] + a[9] * a[2] * a[15] - a[9] * a[3] * a[14] - a[13] * a[2] * a[11] + a[13] * a[3] * a[10]
        inv[5] = a[0] * a[10] * a[15] - a[0] * a[11] * a[14] - a[8] * a[2] * a[15] + a[8] * a[3] * a[14] + a[12] * a[2] * a[11] - a[12] * a[3] * a[10]
        inv[9] = -a[0] * a[9] * a[15] + a[0] * a[11] * a[13] + a[8] * a[1] * a[15] - a[8] * a[3] * a[13] - a[12] * a[1] * a[11] + a[12] * a[3] * a[9]
        inv[13] = a[0] * a[9] * a[14] - a[0] * a[10] * a[13] - a[8] * a[1] * a[14] + a[8] * a[2] * a[13] + a[12] * a[1] * a[10] - a[12] * a[2] * a[9]
        inv[2] = a[1] * a[6] * a[15] - a[1] * a[7] * a[14] - a[5] * a[2] * a[15] + a[5] * a[3] * a[14] + a[13] * a[2] * a[7] - a[13] * a[3] * a[6]
        inv[6] = -a[0] * a[6] * a[15] + a[0] * a[7] * a[14] + a[4] * a[2] * a[15] - a[4] * a[3] * a[14] - a[12] * a[2] * a[7] + a[12] * a[3] * a[6]
        inv[10] = a[0] * a[5] * a[15] - a[0] * a[7] * a[13] - a[4] * a[1] * a[15] + a[4] * a[3] * a[13] + a[12] * a[1] * a[7] - a[12] * a[3] * a[5]
        inv[14] = -a[0] * a[5] * a[14] + a[0] * a[6] * a[13] + a[4] * a[1] * a[14] - a[4] * a[2] * a[13] - a[12] * a[1] * a[6] + a[12] * a[2] * a[5]
        inv[3] = -a[1] * a[6] * a[11] + a[1] * a[7] * a[10] + a[5] * a[2] * a[11] - a[5] * a[3] * a[10] - a[9] * a[2] * a[7] + a[9] * a[3] * a[6]
        inv[7] = a[0] * a[6] * a[11] - a[0] * a[7] * a[10] - a[4] * a[2] * a[11] + a[4] * a[3] * a[10] + a[8] * a[2] * a[7] - a[8] * a[3] * a[6]
        inv[11] = -a[0] * a[5] * a[11] + a[0] * a[7] * a[9] + a[4] * a[1] * a[11] - a[4] * a[3] * a[9] - a[8] * a[1] * a[7] + a[8] * a[3] * a[5]
        inv[15] = a[0] * a[5] * a[10] - a[0] * a[6] * a[9] - a[4] * a[1] * a[10] + a[4] * a[2] * a[9] + a[8] * a[1] * a[6] - a[8] * a[2] * a[5]
        val det = a[0] * inv[0] + a[1] * inv[4] + a[2] * inv[8] + a[3] * inv[12]
        if (abs(det) < 1e-30) return null
        return FloatArray(16) { (inv[it] / det).toFloat() }
    }

    /** Homogeneous point (nx, ny, nz, 1) through [inv], divided by w. */
    fun unproject(inv: FloatArray, nx: Float, ny: Float, nz: Float): FloatArray {
        val x = inv[0] * nx + inv[4] * ny + inv[8] * nz + inv[12]
        val y = inv[1] * nx + inv[5] * ny + inv[9] * nz + inv[13]
        val z = inv[2] * nx + inv[6] * ny + inv[10] * nz + inv[14]
        val w = inv[3] * nx + inv[7] * ny + inv[11] * nz + inv[15]
        return floatArrayOf(x / w, y / w, z / w)
    }

    /** Camera position of a perspective MVP: the point whose clip-space w is 0 is inv * (0, 0, z, 0) for any z. */
    fun eye(inv: FloatArray): FloatArray {
        val w = inv[11]
        return floatArrayOf(inv[8] / w, inv[9] / w, inv[10] / w)
    }
}
