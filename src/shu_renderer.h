#pragma once

#include "math3d.h"
#include "shu_pose.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <immintrin.h>
#include <mutex>
#include <thread>
#include <vector>

namespace shu {

struct RenderOpts {
    int   width          = 200;    // Output buffer width (physical px)
    int   height         = 200;    // Output buffer height (physical px)
    float scale          = 1.0f;   // Character scale multiplier
    float cameraElevDeg  = 20.0f;  // Orthographic camera elevation angle (deg)
    float masterAlpha    = 1.0f;   // Overall alpha (for adjustable translucent fade)
    float subpixelX      = 0.0f;   // Fractional [-0.5, +0.5] subpixel X offset for silky slow glide
    float subpixelY      = 0.0f;   // Fractional [-0.5, +0.5] subpixel Y offset for silky slow glide
    bool  stickerBorder  = true;   // Warm off-white Cat-Cursor style sticker halo (#F6F6F3)
    bool  groundShadow   = true;   // Soft contact drop shadow underneath
    bool  enableFx       = true;   // Floating Zzz / hearts / shock burst / zoomie trail
    bool  bgClearOpaque  = false;  // If true, composite onto opaque bgColor (for PNG preview)
    Color3 bgColor       = Color3::fromHex(0xEAEAEA);
};

enum MatId : uint8_t {
    MAT_NONE    = 0,
    MAT_BODY    = 1,
    MAT_HORN    = 2,   // jade-teal head fins & back fins
    MAT_SPIKE   = 3,   // dorsal ridge fins
    MAT_FOOT    = 4,
    MAT_TAIL    = 5,   // jade-teal tail fan
    MAT_CORD    = 6,   // (retired) slim black neck ring — removed
    MAT_BELT    = 7,   // gold meander ribbon
    MAT_REDCORD = 8,   // red woven cord of the left-ear ornament
    MAT_KNOT    = 9,   // braided knot button (red + gold wraps)
    MAT_CHARM   = 10,  // hanging charm (cream top with coral zig-zag + coral red body)
};

// Lightweight zero-dependency persistent worker pool (0% CPU when idle/silenced!)
class MiniPool {
public:
    explicit MiniPool(int maxWorkers = 8) {
        int hw = static_cast<int>(std::thread::hardware_concurrency());
        int n = std::clamp(hw > 0 ? hw : 1, 1, maxWorkers);
        workerCount_ = n;
        for (int i = 1; i < n; ++i) {
            workers_.emplace_back([this, i]() { workerLoop(i); });
        }
    }

    ~MiniPool() {
        stop_.store(true, std::memory_order_release);
        gen_.fetch_add(1, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mtx_);
        }
        cvStart_.notify_all();
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
    }

    MiniPool(const MiniPool&) = delete;
    MiniPool& operator=(const MiniPool&) = delete;

    void parallelRows(int y0, int y1, const std::function<void(int, int)>& fn) {
        int rows = y1 - y0 + 1;
        if (rows <= 16 || workerCount_ <= 1) {
            fn(y0, y1);
            return;
        }
        jobFn_ = &fn;
        jobY0_ = y0;
        jobY1_ = y1;
        remaining_.store(workerCount_ - 1, std::memory_order_release);
        gen_.fetch_add(1, std::memory_order_release);
        if (sleepingWorkers_.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(mtx_);
            cvStart_.notify_all();
        }

        int chunk = (rows + workerCount_ - 1) / workerCount_;
        int my0 = y0;
        int my1 = std::min(y1, y0 + chunk - 1);
        if (my0 <= my1) fn(my0, my1);

        // Short spin wait avoids OS wakeup latency (~0.002ms vs ~0.5ms), while workers sleep at 0% CPU when idle!
        while (remaining_.load(std::memory_order_acquire) > 0) {
            _mm_pause();
        }
    }

private:
    int workerCount_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mtx_;
    std::condition_variable cvStart_;
    std::atomic<int> remaining_{0};
    std::atomic<int> sleepingWorkers_{0};
    std::atomic<uint64_t> gen_{0};
    std::atomic<bool> stop_{false};
    const std::function<void(int, int)>* jobFn_ = nullptr;
    int jobY0_ = 0, jobY1_ = 0;

    void workerLoop(int id) {
        uint64_t myGen = 0;
        for (;;) {
            // Brief spin (~150us) for consecutive passes within a frame, then OS sleep (0% CPU between frames/when silenced!)
            int spins = 0;
            while (gen_.load(std::memory_order_acquire) == myGen) {
                if (stop_.load(std::memory_order_relaxed)) return;
                if (++spins < 1200) {
                    _mm_pause();
                } else {
                    sleepingWorkers_.fetch_add(1, std::memory_order_acq_rel);
                    {
                        std::unique_lock<std::mutex> lk(mtx_);
                        cvStart_.wait(lk, [&]() {
                            return gen_.load(std::memory_order_acquire) != myGen || stop_.load(std::memory_order_relaxed);
                        });
                    }
                    sleepingWorkers_.fetch_sub(1, std::memory_order_acq_rel);
                    if (stop_.load(std::memory_order_relaxed)) return;
                    break;
                }
            }
            if (stop_.load(std::memory_order_relaxed)) return;
            myGen = gen_.load(std::memory_order_acquire);

            int rows = jobY1_ - jobY0_ + 1;
            int chunk = (rows + workerCount_ - 1) / workerCount_;
            int sy0 = jobY0_ + id * chunk;
            int sy1 = std::min(jobY1_, sy0 + chunk - 1);
            if (sy0 <= sy1 && jobFn_) {
                (*jobFn_)(sy0, sy1);
            }
            remaining_.fetch_sub(1, std::memory_order_release);
        }
    }
};

class ShuRenderer {
public:
    // ---- Palette: gray plush body + jade-teal fins + gold meander ribbon + vermilion eyes ----
    static constexpr Color3 COL_BODY_BASE   = Color3::fromHex(0x848A8E);
    static constexpr Color3 COL_BODY_LIT    = Color3::fromHex(0xDCE2E5);
    static constexpr Color3 COL_BODY_SHAD   = Color3::fromHex(0x565C60);

    static constexpr Color3 COL_TEAL_BASE   = Color3::fromHex(0x0C8F79);
    static constexpr Color3 COL_TEAL_LIT    = Color3::fromHex(0x3BC2A8);
    static constexpr Color3 COL_TEAL_SHAD   = Color3::fromHex(0x086656);
    static constexpr Color3 COL_TEAL_TIP    = Color3::fromHex(0x11A18A);

    static constexpr Color3 COL_YEL_BASE    = Color3::fromHex(0xE8BE42);
    static constexpr Color3 COL_YEL_LIT     = Color3::fromHex(0xF8DD74);
    static constexpr Color3 COL_YEL_SHAD    = Color3::fromHex(0xB38A22);
    static constexpr Color3 COL_BAND_INK    = Color3::fromHex(0x2E2616);

    static constexpr Color3 COL_EYE_RED     = Color3::fromHex(0xE04E2C);
    static constexpr Color3 COL_INK_DARK    = Color3::fromHex(0x17181A);
    static constexpr Color3 COL_TONGUE      = Color3::fromHex(0xEA8A74);
    static constexpr Color3 COL_BLUSH       = Color3::fromHex(0xE89284);

    static constexpr Color3 COL_CORD_BASE   = Color3::fromHex(0x24262A);
    static constexpr Color3 COL_CORD_LIT    = Color3::fromHex(0x40444A);
    static constexpr Color3 COL_CORD_SHAD   = Color3::fromHex(0x121316);

    // Bright cyan embroidered brow dots
    static constexpr Color3 COL_BROW_BASE   = Color3::fromHex(0x1AA6CC);
    static constexpr Color3 COL_BROW_EDGE   = Color3::fromHex(0x0C6C8A);

    // Left-ear ornament: red woven cord, braided knot with gold wraps, hanging charm
    static constexpr Color3 COL_CORDRED_BASE = Color3::fromHex(0xD43A2E);
    static constexpr Color3 COL_CORDRED_LIT  = Color3::fromHex(0xF25C4B);
    static constexpr Color3 COL_CORDRED_SHAD = Color3::fromHex(0x9B241C);
    static constexpr Color3 COL_KNOT_BASE    = Color3::fromHex(0xDC4526);
    static constexpr Color3 COL_KNOT_LIT     = Color3::fromHex(0xF8733D);
    static constexpr Color3 COL_KNOT_SHAD    = Color3::fromHex(0xA52D16);
    static constexpr Color3 COL_KNOTGOLD_BASE= Color3::fromHex(0xF0AE38);
    static constexpr Color3 COL_KNOTGOLD_LIT = Color3::fromHex(0xFFD26A);
    static constexpr Color3 COL_KNOTGOLD_SHAD= Color3::fromHex(0xC0831E);
    static constexpr Color3 COL_CREAM_BASE   = Color3::fromHex(0xF7C991);
    static constexpr Color3 COL_CREAM_LIT    = Color3::fromHex(0xFFE2B8);
    static constexpr Color3 COL_CREAM_SHAD   = Color3::fromHex(0xD6A26B);
    static constexpr Color3 COL_CHARMRED_BASE= Color3::fromHex(0xEE4B45);
    static constexpr Color3 COL_CHARMRED_LIT = Color3::fromHex(0xFF6C62);
    static constexpr Color3 COL_CHARMRED_SHAD= Color3::fromHex(0xC0322E);
    static constexpr Color3 COL_CHARMOTIF    = Color3::fromHex(0xE6473C);

    static constexpr Color3 COL_OUTLINE     = Color3::fromHex(0x232629);
    static constexpr Color3 COL_STICKER     = Color3::fromHex(0xF6F6F3);

    void render(const ShuPose& pose, const RenderOpts& opts, uint8_t* outPixels, bool outRGBA = false) {
        const int W = opts.width;
        const int H = opts.height;
        if (W <= 0 || H <= 0) return;

        ensureBuffers(W, H);
        prepareFrame(pose, opts);

        const float inkPx = std::max(1.25f, 1.55f * (pxPerUnit_ / 72.0f));
        const float stickerPx = opts.stickerBorder ? std::max(2.0f, 2.75f * (pxPerUnit_ / 72.0f)) : 0.0f;
        const float outlinePadPx = inkPx + stickerPx + 2.0f;
        const float outlinePadWorld = outlinePadPx * invPxPerUnit_;

        // Update padded bounding spheres for exact continuous minDist outline tracing!
        for (int i = 0; i < NUM_PARTS; ++i) {
            float pr = partSphRad_[i] + outlinePadWorld;
            partPadRad_[i] = pr;
            partPadRadSq_[i] = pr * pr;
        }
        const float allPadRad = allSphereRad_ + outlinePadWorld;
        const float allPadRadSq = allPadRad * allPadRad;

        int x0 = std::max(0, static_cast<int>(std::floor(charScreenCx_ - charScreenRad_ - outlinePadPx - 2.0f)));
        int x1 = std::min(W - 1, static_cast<int>(std::ceil(charScreenCx_ + charScreenRad_ + outlinePadPx + 2.0f)));
        int y0 = std::max(0, static_cast<int>(std::floor(charScreenCy_ - charScreenRad_ - outlinePadPx - 2.0f)));
        int y1 = std::min(H - 1, static_cast<int>(std::ceil(charScreenCy_ + charScreenRad_ + outlinePadPx + 2.0f)));

        std::fill(hitMask_.begin(), hitMask_.end(), 0);
        std::fill(matBuf_.begin(), matBuf_.end(), static_cast<uint8_t>(MAT_NONE));
        std::fill(alphaBuf_.begin(), alphaBuf_.end(), 0.0f);
        std::fill(depthBuf_.begin(), depthBuf_.end(), -1e6f); // Camera Z (higher = closer!)
        std::fill(minDistPx_.begin(), minDistPx_.end(), 99.0f);

        // 1. Camera-Z invariant 4x4 coarse pre-march (4x fewer coarse probes, ZERO block seams!)
        const int cw = (W + 3) >> 2;
        const int ch = (H + 3) >> 2;
        const int cx0 = x0 >> 2, cx1 = x1 >> 2;
        const int cy0 = y0 >> 2, cy1 = y1 >> 2;
        const float coarseKeepDist = outlinePadWorld + invPxPerUnit_ * 4.5f;

        pool_.parallelRows(cy0, cy1, [&](int r0, int r1) {
            for (int by = r0; by <= r1; ++by) {
                float cy = (centerY_ - (by * 4 + 2.0f)) * invPxPerUnit_;
                for (int bx = cx0; bx <= cx1; ++bx) {
                    float cx = ((bx * 4 + 2.0f) - centerX_) * invPxPerUnit_;
                    float dx = cx - allSphereCam_.x;
                    float dy = cy - allSphereCam_.y;
                    int cIdx = by * cw + bx;
                    if (dx * dx + dy * dy > allPadRadSq) {
                        coarseState_[cIdx] = 0;
                        continue;
                    }
                    float hitZCam = -1e6f, minD = 1e6f;
                    bool hit = traceCoarse(cx, cy, hitZCam, minD);
                    if (hit) {
                        coarseState_[cIdx] = 2;
                        coarseHitZ_[cIdx] = hitZCam;
                    } else if (minD < coarseKeepDist) {
                        coarseState_[cIdx] = 1;
                        coarseHitZ_[cIdx] = 1e6f;
                    } else {
                        coarseState_[cIdx] = 0;
                    }
                }
            }
        });

        // 2. Full-resolution primary raymarch pass (interior tiles skip outline padding & converge in 2-4 steps!)
        pool_.parallelRows(y0, y1, [&](int r0, int r1) {
            for (int py = r0; py <= r1; ++py) {
                float cy = (centerY_ - (py + 0.5f)) * invPxPerUnit_;
                int by = py >> 2;
                for (int px = x0; px <= x1; ++px) {
                    int bx = px >> 2;
                    int cIdx = by * cw + bx;
                    uint8_t cs = coarseState_[cIdx];
                    if (cs == 0) continue;

                    float cx = ((px + 0.5f) - centerX_) * invPxPerUnit_;
                    int idx = py * W + px;

                    bool safeInt = (cs == 2) && bxSafeSmooth(bx, by, cw, ch);
                    float seedZ = safeInt ? (coarseHitZ_[cIdx] + 0.14f) : 1e6f;
                    float padW  = safeInt ? 0.0f : outlinePadWorld;

                    RayHit h = traceRay(cx, cy, seedZ, padW, !safeInt);
                    if (h.hit) {
                        hitMask_[idx] = 1;
                        matBuf_[idx] = h.mat;
                        depthBuf_[idx] = h.zCam;
                        posBuf_[idx] = h.posLocal;
                        normBuf_[idx] = h.normalLoc;
                        alphaBuf_[idx] = 1.0f;
                        minDistPx_[idx] = 0.0f;
                        colBuf_[idx] = shadeHit(h, invPxPerUnit_, true);
                    } else if (h.minDist < outlinePadWorld) {
                        minDistPx_[idx] = h.minDist * pxPerUnit_;
                    }
                }
            }
        });

        // 3. Lightweight Adaptive Anti-Aliasing (parallelized!):
        //    (a) 1-pixel thin outer perimeter (~450 px total!) gets true 2x2 subpixel coverage between body & ink!
        //    (b) True floating overlapping edges (foreground part floating in front of farther part) get soft AA!
        //    (c) Body face & checkerboard high-contrast pixels get ZERO-RAYMARCH 4x tangent-plane supersampling!
        static constexpr float OFF[4][2] = {{-0.25f, -0.25f}, {0.25f, -0.25f}, {-0.25f, 0.25f}, {0.25f, 0.25f}};
        int sy0 = std::max(1, y0), sy1 = std::min(H - 2, y1);
        int sx0 = std::max(1, x0), sx1 = std::min(W - 2, x1);

        // Snapshot primary pass colors so parallel neighbor reads in Pass 3 are 100% data-race free!
        if (sy0 <= sy1) {
            size_t copyStart = static_cast<size_t>(sy0 - 1) * W;
            size_t copyCount = static_cast<size_t>(sy1 - sy0 + 3) * W;
            std::memcpy(colSnap_.data() + copyStart, colBuf_.data() + copyStart, copyCount * sizeof(Color3));
        }

        pool_.parallelRows(sy0, sy1, [&](int r0, int r1) {
            for (int py = r0; py <= r1; ++py) {
                for (int px = sx0; px <= sx1; ++px) {
                    int idx = py * W + px;
                    uint8_t hm = hitMask_[idx];

                    // Check if on 1px outer silhouette perimeter (hit pixel touching miss OR miss pixel < 1.1px from hit)
                    bool onOuterPerim = false;
                    if (hm == 1) {
                        if (hitMask_[idx - 1] == 0 || hitMask_[idx + 1] == 0 ||
                            hitMask_[idx - W] == 0 || hitMask_[idx + W] == 0) {
                            onOuterPerim = true;
                        }
                    } else if (minDistPx_[idx] < 1.15f) {
                        if (hitMask_[idx - 1] == 1 || hitMask_[idx + 1] == 1 ||
                            hitMask_[idx - W] == 1 || hitMask_[idx + W] == 1) {
                            onOuterPerim = true;
                        }
                    }

                    if (onOuterPerim) {
                        Color3 acc{0, 0, 0};
                        float aAcc = 0.0f;
                        for (int s = 0; s < 4; ++s) {
                            float cx = ((px + 0.5f + OFF[s][0]) - centerX_) * invPxPerUnit_;
                            float cy = (centerY_ - (py + 0.5f + OFF[s][1])) * invPxPerUnit_;
                            RayHit sh = traceRay(cx, cy, 1e6f, 0.0f, false);
                            if (sh.hit) {
                                acc = acc + shadeHit(sh, invPxPerUnit_ * 0.55f, false);
                                aAcc += 1.0f;
                            }
                        }
                        if (aAcc > 0.0f) {
                            colBuf_[idx] = acc * (1.0f / aAcc);
                            alphaBuf_[idx] = aAcc * 0.25f;
                        } else {
                            alphaBuf_[idx] = 0.0f;
                        }
                        continue;
                    }

                    if (hm != 1) continue;

                    // Soft AA darkening ONLY on genuine overlapping depth jumps (e.g. horn/tail floating over body, NOT grazing curves!)
                    float z0 = depthBuf_[idx];
                    uint8_t m = matBuf_[idx];
                    float maxJump = 0.0f;
                    const int nbrs[4] = {idx - 1, idx + 1, idx - W, idx + W};
                    for (int k = 0; k < 4; ++k) {
                        int ni = nbrs[k];
                        if (hitMask_[ni] != 1) continue;
                        if (matBuf_[ni] != m) {
                            float dz = z0 - depthBuf_[ni]; // positive when current pixel is CLOSER than neighbor
                            if (dz > 0.14f) maxJump = std::max(maxJump, dz);
                        }
                    }
                    if (maxJump > 0.14f) {
                        float edgeW = smoothstep(0.14f, 0.34f, maxJump) * 0.42f;
                        colBuf_[idx] = lerpColor(colBuf_[idx], COL_OUTLINE, edgeW);
                    }

                    // ZERO-RAYMARCH 4x tangent-plane supersampling on face decals & 5-square flank checkerboard!
                    if (m == MAT_BODY) {
                        const Color3& c0 = colSnap_[idx];
                        const Color3& cL = colSnap_[idx - 1];
                        const Color3& cR = colSnap_[idx + 1];
                        const Color3& cU = colSnap_[idx - W];
                        const Color3& cD = colSnap_[idx + W];
                        float diff = std::fabs(c0.r - cL.r) + std::fabs(c0.g - cL.g) +
                                     std::fabs(c0.r - cR.r) + std::fabs(c0.g - cR.g) +
                                     std::fabs(c0.r - cU.r) + std::fabs(c0.g - cU.g) +
                                     std::fabs(c0.r - cD.r) + std::fabs(c0.g - cD.g);
                        if (diff > 0.08f) {
                            Vec3 p0 = posBuf_[idx];
                            Vec3 n0 = normBuf_[idx];
                            Vec3 camR = camToLocal_.c0;
                            Vec3 camU = camToLocal_.c1;
                            float ndr = dot(n0, rayDirLocal_);
                            float invNdr = (std::fabs(ndr) > 0.25f) ? (1.0f / ndr) : 0.0f;
                            Vec3 dpdx = (camR - rayDirLocal_ * (dot(n0, camR) * invNdr)) * invPxPerUnit_;
                            Vec3 dpdy = (camU - rayDirLocal_ * (dot(n0, camU) * invNdr)) * invPxPerUnit_;

                            Color3 acc{0, 0, 0};
                            RayHit fakeH;
                            fakeH.hit = true;
                            fakeH.mat = MAT_BODY;
                            fakeH.seamDist = 1.0f;
                            fakeH.normalLoc = n0;
                            fakeH.normalCam = normalize(localToCam_.mul(n0));
                            for (int s = 0; s < 4; ++s) {
                                fakeH.posLocal = p0 + dpdx * OFF[s][0] - dpdy * OFF[s][1];
                                acc = acc + shadeHit(fakeH, invPxPerUnit_ * 0.5f, false);
                            }
                            colBuf_[idx] = acc * 0.25f;
                        }
                    }
                }
            }
        });

        // 4. Final Compositing (ONLY inside active character + shadow + FX dirty bbox!)
        const float masterA = clampf(opts.masterAlpha, 0.0f, 1.0f);
        const bool hasFgFx = opts.enableFx && (pose.fxZzz > 0.02f || pose.fxHearts > 0.02f || pose.fxShock > 0.02f || pose.fxSpark > 0.02f);
        const bool hasRainbow = opts.enableFx && (pose.fxRainbow > 0.02f);
        const float aaPx = 0.72f;

        if (!opts.bgClearOpaque) {
            std::memset(outPixels, 0, static_cast<size_t>(W) * H * 4);
        } else {
            uint8_t br = toByte(opts.bgColor.r), bg = toByte(opts.bgColor.g), bb = toByte(opts.bgColor.b);
            for (int i = 0; i < W * H; ++i) {
                uint8_t* p = outPixels + i * 4;
                if (outRGBA) { p[0] = br; p[1] = bg; p[2] = bb; p[3] = 255; }
                else         { p[0] = bb; p[1] = bg; p[2] = br; p[3] = 255; }
            }
        }

        int cxMin = hasRainbow ? 0 : std::max(0, std::min(x0, static_cast<int>(std::floor(centerX_ - 0.85f * pxPerUnit_))));
        int cxMax = hasRainbow ? (W - 1) : std::min(W - 1, std::max(x1, static_cast<int>(std::ceil(centerX_ + 0.85f * pxPerUnit_))));
        int cyMin = hasFgFx ? 0 : std::max(0, y0);
        int cyMax = std::min(H - 1, std::max(y1, static_cast<int>(std::ceil(centerY_ + 0.42f * pxPerUnit_))));

        pool_.parallelRows(cyMin, cyMax, [&](int r0, int r1) {
            for (int py = r0; py <= r1; ++py) {
                float cy = (centerY_ - (py + 0.5f)) * invPxPerUnit_;
                for (int px = cxMin; px <= cxMax; ++px) {
                    int idx = py * W + px;
                    float dOut = minDistPx_[idx];
                    float bodyA = alphaBuf_[idx];
                    // Ultra-fast skip when strictly outside outline, shadow band, and active FX!
                    if (bodyA <= 0.002f && dOut >= inkPx + stickerPx + aaPx && !hasFgFx && !hasRainbow && cy > 0.25f) {
                        continue;
                    }
                    float cx = ((px + 0.5f) - centerX_) * invPxPerUnit_;

                    Color3 dstCol = opts.bgClearOpaque ? opts.bgColor : Color3{0, 0, 0};
                    float  dstA   = opts.bgClearOpaque ? 1.0f : 0.0f;

                    auto blendOver = [&](const Color3& srcC, float srcA) {
                        srcA = clampf(srcA, 0.0f, 1.0f);
                        if (srcA <= 1e-4f) return;
                        float outA = srcA + dstA * (1.0f - srcA);
                        if (outA > 1e-5f) {
                            float invOut = 1.0f / outA;
                            float dstW = dstA * (1.0f - srcA);
                            dstCol.r = (srcC.r * srcA + dstCol.r * dstW) * invOut;
                            dstCol.g = (srcC.g * srcA + dstCol.g * dstW) * invOut;
                            dstCol.b = (srcC.b * srcA + dstCol.b * dstW) * invOut;
                        }
                        dstA = outA;
                    };

                    if (opts.groundShadow && cy < 0.28f && cy > -0.40f) {
                        float shA = evalGroundShadow(cx, cy, pose);
                        if (shA > 0.002f) blendOver(Color3{0.10f, 0.13f, 0.18f}, shA * masterA);
                    }

                    if (hasRainbow) {
                        Color3 rbCol;
                        float rbA = evalRainbowTrail(cx, cy, pose, rbCol);
                        if (rbA > 0.005f) blendOver(rbCol, rbA * pose.fxRainbow * masterA);
                    }

                    if (opts.stickerBorder && dOut < inkPx + stickerPx + aaPx) {
                        float stickA = 1.0f - smoothstep(inkPx + stickerPx - aaPx, inkPx + stickerPx + aaPx, dOut);
                        if (stickA > 0.002f) blendOver(COL_STICKER, stickA * masterA);
                    }
                    if (dOut < inkPx + aaPx) {
                        float outInkA = 1.0f - smoothstep(inkPx - aaPx, inkPx + aaPx, dOut);
                        if (outInkA > 0.002f) blendOver(COL_OUTLINE, outInkA * masterA);
                    }

                    if (bodyA > 0.002f) {
                        blendOver(colBuf_[idx], bodyA * masterA);
                    }

                    if (hasFgFx) {
                        Color3 fxC;
                        float fxA = evalForegroundFx(cx, cy, pose, fxC);
                        if (fxA > 0.002f) blendOver(fxC, fxA * masterA);
                    }

                    if (!opts.bgClearOpaque && dstA <= 1e-4f) continue;

                    uint8_t* p = outPixels + idx * 4;
                    if (outRGBA) {
                        p[0] = toByte(dstCol.r);
                        p[1] = toByte(dstCol.g);
                        p[2] = toByte(dstCol.b);
                        p[3] = toByte(dstA);
                    } else {
                        p[0] = toByte(dstCol.b * dstA);
                        p[1] = toByte(dstCol.g * dstA);
                        p[2] = toByte(dstCol.r * dstA);
                        p[3] = toByte(dstA);
                    }
                }
            }
        });
    }

private:
    static constexpr int NUM_PARTS = 7;

    struct RayHit {
        bool     hit       = false;
        float    zCam      = -1e6f; // Camera-space hit Z (higher = closer)
        float    minDist   = 1e6f;
        float    seamDist  = 1e6f;  // Exact continuous SDF distance to nearest OTHER material!
        uint8_t  mat       = MAT_NONE;
        uint8_t  otherMat  = MAT_NONE;
        uint32_t mask      = 0;
        float    aux       = 0.0f;
        Vec3     posLocal  = {};
        Vec3     normalLoc = {};
        Vec3     normalCam = {};
    };

    struct PartEval {
        float   d        = 1e6f;
        float   d2       = 1e6f;   // Closest DIFFERENT material distance for analytic AA seam ink!
        uint8_t mat      = MAT_NONE;
        uint8_t mat2     = MAT_NONE;
        float   aux      = 0.0f;
    };

    MiniPool pool_{12};

    float pxPerUnit_ = 72.0f;
    float invPxPerUnit_ = 1.0f / 72.0f;
    float centerX_ = 100.0f;
    float centerY_ = 112.0f;

    Mat3 camToLocal_{};
    Mat3 localToCam_{};
    Vec3 rootOffsetCam_{};
    Vec3 rayDirLocal_{0, 0, -1};
    Vec3 lightDirLocal_{};

    ShuPose pose_{};
    float invSqY_ = 1.0f;
    float invStXZ_ = 1.0f;
    float scaleComp_ = 1.0f;
    float longAmt_ = 0.0f;

    struct Cone {
        Vec3  a{};
        Vec3  b{};
        float ra = 0.1f;
        float rb = 0.02f;
    };

    Vec3 pHead_{}, pMid_{}, pRump_{}, pTailTip_{};

    // Jade-teal head fins: forked big horns (small front tine + big rear tine per side) + 1 crown spike
    Cone hornCones_[8]{};
    int  numHornCones_ = 7;
    // Left-ear ornament: red cord wraps + braided knot + string + hanging charm
    Mat3 ornEarBasis_{};
    Vec3 ornCordC1_{}, ornCordC2_{};
    float ornCordR1_ = 0.158f, ornCordR2_ = 0.152f;
    Vec3 ornKnotA_{}, ornKnotB_{};
    Vec3 ornStringA_{}, ornStringB_{};
    Vec3 ornConnA_{}, ornConnB_{};   // short cord link from the ring gather point to the knot top
    Mat3 charmBasis_{};
    Vec3 charmCenter_{};
    static constexpr float CHARM_HW      = 0.056f;
    static constexpr float CHARM_HH      = 0.205f;
    static constexpr float CHARM_TH      = 0.008f;
    static constexpr float CHARM_SPLIT_Y = 0.034f;
    // 2 dorsal ridge fins behind the neck band (graded smaller toward the tail)
    Cone spikeCones_[3]{};
    int  numSpikeCones_ = 2;

    Vec3 footC_[4]{};
    Vec3 footR_[4]{};
    Vec3 tailAnchor_{};
    Mat3 tailBasis_{};

    Vec3  allSphereCam_{};
    float allSphereRad_ = 1.5f;
    float charScreenCx_ = 100.0f, charScreenCy_ = 100.0f, charScreenRad_ = 90.0f;

    Vec3  partSphCam_[NUM_PARTS]{};
    float partSphRad_[NUM_PARTS]{};
    float partPadRad_[NUM_PARTS]{};
    float partPadRadSq_[NUM_PARTS]{};

    int bufW_ = 0, bufH_ = 0;
    std::vector<uint8_t> coarseState_;
    std::vector<float>   coarseHitZ_;
    std::vector<uint8_t> hitMask_;
    std::vector<uint8_t> matBuf_;
    std::vector<float>   alphaBuf_;
    std::vector<float>   depthBuf_;
    std::vector<Vec3>    posBuf_;
    std::vector<Vec3>    normBuf_;
    std::vector<Color3>  colBuf_;
    std::vector<Color3>  colSnap_;
    std::vector<float>   minDistPx_;

    static uint8_t toByte(float v) {
        int iv = static_cast<int>(std::lround(clampf(v, 0.0f, 1.0f) * 255.0f));
        return static_cast<uint8_t>(iv < 0 ? 0 : (iv > 255 ? 255 : iv));
    }

    // Only seed from coarse block if all 4 neighbors hit at nearly the SAME depth (eliminates depth seams!)
    bool bxSafeSmooth(int bx, int by, int cw, int ch) const {
        if (bx <= 0 || by <= 0 || bx >= cw - 1 || by >= ch - 1) return false;
        int idx = by * cw + bx;
        if (coarseState_[idx - 1] != 2 || coarseState_[idx + 1] != 2 ||
            coarseState_[idx - cw] != 2 || coarseState_[idx + cw] != 2) return false;
        float z0 = coarseHitZ_[idx];
        return std::fabs(coarseHitZ_[idx - 1] - z0) < 0.12f &&
               std::fabs(coarseHitZ_[idx + 1] - z0) < 0.12f &&
               std::fabs(coarseHitZ_[idx - cw] - z0) < 0.12f &&
               std::fabs(coarseHitZ_[idx + cw] - z0) < 0.12f;
    }

    void ensureBuffers(int W, int H) {
        if (W == bufW_ && H == bufH_) return;
        bufW_ = W;
        bufH_ = H;
        size_t n = static_cast<size_t>(W) * H;
        size_t cn = static_cast<size_t>((W + 3) >> 2) * ((H + 3) >> 2);
        coarseState_.resize(cn);
        coarseHitZ_.resize(cn);
        hitMask_.resize(n);
        matBuf_.resize(n);
        alphaBuf_.resize(n);
        depthBuf_.resize(n);
        posBuf_.resize(n);
        normBuf_.resize(n);
        colBuf_.resize(n);
        colSnap_.resize(n);
        minDistPx_.resize(n);
    }

    void prepareFrame(const ShuPose& pose, const RenderOpts& opts) {
        pose_ = pose;
        longAmt_ = clampf(pose.longBean, 0.0f, 1.0f);

        float baseUnit = std::min(opts.width, opts.height) * 0.35f * opts.scale;
        if (longAmt_ > 0.01f) {
            baseUnit *= lerpf(1.0f, 0.75f, longAmt_);
        }
        pxPerUnit_ = std::max(16.0f, baseUnit);
        invPxPerUnit_ = 1.0f / pxPerUnit_;
        centerX_ = opts.width * 0.50f + opts.subpixelX;
        centerY_ = opts.height * lerpf(0.69f, 0.81f, longAmt_) + opts.subpixelY;

        float elev = opts.cameraElevDeg * DEG2RAD;
        Mat3 camRot = Mat3::rotX(elev);
        Mat3 charToWorld = Mat3::fromEulerYXZ(pose.yaw, -pose.pitch, pose.roll);
        localToCam_ = Mat3::mul(camRot, charToWorld);
        camToLocal_ = {
            {localToCam_.c0.x, localToCam_.c1.x, localToCam_.c2.x},
            {localToCam_.c0.y, localToCam_.c1.y, localToCam_.c2.y},
            {localToCam_.c0.z, localToCam_.c1.z, localToCam_.c2.z}
        };
        rootOffsetCam_ = camRot.mul({0.0f, pose.bounceY, 0.0f});
        rayDirLocal_ = normalize(camToLocal_.mul({0.0f, 0.0f, -1.0f}));

        Vec3 lightCam = normalize(Vec3{-0.40f, 0.72f, 0.57f});
        lightDirLocal_ = normalize(camToLocal_.mul(lightCam));

        float sqY = clampf(pose.squashY, 0.65f, 1.45f);
        float stXZ = clampf(pose.stretchXZ, 0.70f, 1.40f);
        invSqY_ = 1.0f / sqY;
        invStXZ_ = 1.0f / stXZ;
        scaleComp_ = std::min(sqY, stXZ);

        // ---- Spine: big round plush head + tapering fish-dragon tail ----
        float wag = pose.tailWag;
        float tLift = pose.tailLift;
        Vec3 p0Norm{0.0f, 0.50f,  0.16f};
        Vec3 p1Norm{0.0f, 0.49f, -0.14f};
        Vec3 p2Norm{wag * 0.12f, 0.525f + tLift * 0.05f, -0.56f};
        Vec3 p3Norm{wag * 0.32f, 0.560f + tLift * 0.22f, -0.99f};

        Vec3 p0Long{0.0f, 1.46f,  0.12f};
        Vec3 p1Long{0.0f, 0.92f,  0.08f};
        Vec3 p2Long{wag * 0.08f, 0.40f, -0.06f};
        Vec3 p3Long{wag * 0.26f, 0.28f + tLift * 0.12f, -0.64f};

        pHead_    = lerp3(p0Norm, p0Long, longAmt_);
        pMid_     = lerp3(p1Norm, p1Long, longAmt_);
        pRump_    = lerp3(p2Norm, p2Long, longAmt_);
        pTailTip_ = lerp3(p3Norm, p3Long, longAmt_);

        // ---- Jade-teal head fins (ride on the head) ----
        float hw = pose.hornWiggle;
        Vec3 hOff = pHead_ - p0Norm;

        // Forked big horns: per side = SMALL front tine + BIG rear tine (big tine made of 2 leaf segments)
        // 0,1: big rear tine base -> mid (set slightly back)
        hornCones_[0] = {hOff + Vec3{ 0.295f, 0.650f,  0.075f}, hOff + Vec3{ 0.425f + hw * 0.11f, 0.900f, -0.020f}, 0.160f, 0.118f};
        hornCones_[1] = {hOff + Vec3{-0.295f, 0.650f,  0.075f}, hOff + Vec3{-0.425f + hw * 0.11f, 0.900f, -0.020f}, 0.160f, 0.118f};
        // 2,3: big rear tine mid -> tip (leans backward)
        hornCones_[2] = {hOff + Vec3{ 0.425f, 0.900f, -0.020f}, hOff + Vec3{ 0.575f + hw * 0.22f, 1.165f, -0.165f}, 0.118f, 0.024f};
        hornCones_[3] = {hOff + Vec3{-0.425f, 0.900f, -0.020f}, hOff + Vec3{-0.575f + hw * 0.22f, 1.165f, -0.165f}, 0.118f, 0.024f};
        // 4,5: small FRONT tine sprouting from the front of the big horn, leaning forward
        hornCones_[4] = {hOff + Vec3{ 0.392f, 0.805f,  0.110f}, hOff + Vec3{ 0.470f + hw * 0.10f, 1.010f,  0.320f}, 0.076f, 0.017f};
        hornCones_[5] = {hOff + Vec3{-0.392f, 0.805f,  0.110f}, hOff + Vec3{-0.470f + hw * 0.10f, 1.010f,  0.320f}, 0.076f, 0.017f};
        // 6: crown spike #1 — sits IN FRONT of the gold neck band (clear of it in 3D and in top view)
        hornCones_[6] = {hOff + Vec3{ 0.000f, 0.850f, -0.010f}, hOff + Vec3{ 0.000f, 1.130f, -0.055f}, 0.105f, 0.024f};
        numHornCones_ = 7;

        // ---- Dorsal spikes #2 & #3 behind the gold neck band (graded: #2 large, #3 smaller) ----
        Vec3 dA[2] = {
            {wag * 0.050f, 0.805f, -0.315f},
            {wag * 0.157f, 0.700f, -0.640f}
        };
        Vec3 dB[2] = {
            {wag * 0.083f, 1.000f, -0.430f},
            {wag * 0.208f, 0.855f, -0.750f}
        };
        Vec3 lA[2] = {
            {0.0f, 0.800f, -0.280f},
            {0.0f, 0.660f, -0.250f}
        };
        Vec3 lB[2] = {
            {0.0f, 0.840f, -0.450f},
            {0.0f, 0.690f, -0.420f}
        };
        static constexpr float dR0[2] = {0.088f, 0.070f};
        static constexpr float dR1[2] = {0.021f, 0.018f};
        for (int i = 0; i < 2; ++i) {
            spikeCones_[i] = {lerp3(dA[i], lA[i], longAmt_), lerp3(dB[i], lB[i], longAmt_), dR0[i], dR1[i]};
        }
        numSpikeCones_ = 2;

        // ---- 4 Leaf-shaped jade-teal feet ----
        Vec3 flNorm = Vec3{ 0.350f, 0.080f,  0.295f} + pose.footFL;
        Vec3 frNorm = Vec3{-0.350f, 0.080f,  0.295f} + pose.footFR;
        Vec3 blNorm = Vec3{ 0.330f, 0.072f, -0.245f} + pose.footBL;
        Vec3 brNorm = Vec3{-0.330f, 0.072f, -0.245f} + pose.footBR;

        Vec3 flLong{ 0.245f, 0.072f,  0.265f};
        Vec3 frLong{-0.245f, 0.072f,  0.265f};
        Vec3 blLong{ 0.205f, 0.064f, -0.070f};
        Vec3 brLong{-0.205f, 0.064f, -0.070f};

        footC_[0] = lerp3(flNorm, flLong, longAmt_);
        footC_[1] = lerp3(frNorm, frLong, longAmt_);
        footC_[2] = lerp3(blNorm, blLong, longAmt_);
        footC_[3] = lerp3(brNorm, brLong, longAmt_);

        footR_[0] = {0.168f, 0.078f, 0.112f};
        footR_[1] = {0.168f, 0.078f, 0.112f};
        footR_[2] = {0.148f, 0.070f, 0.102f};
        footR_[3] = {0.148f, 0.070f, 0.102f};

        // ---- Horn ornament on the LEFT big ear (+X): red cord wraps + knot & charm hanging straight DOWN ----
        // The plush flank bulges past the ear ring once the head ellipsoid and the body capsule are
        // smooth-unioned, so a plumb line dropped from the gather point would sink into the belly.
        // Solve the smallest outward offset that keeps the whole assembly (cord, knot, string, charm)
        // clear of the body and feet; the offset is recomputed every frame in the same space as the SDFs.
        {
            Vec3 eBase = hornCones_[0].a;
            Vec3 eMid  = hornCones_[0].b;
            float eLen = length(eMid - eBase);
            Vec3 eDir  = normalize(eMid - eBase);
            ornEarBasis_ = Mat3::basisFromAxis(eDir, {0.0f, 0.0f, 1.0f});
            ornCordC1_ = eBase + eDir * (eLen * 0.200f);
            ornCordC2_ = eBase + eDir * (eLen * 0.310f);
            ornCordR1_ = 0.160f;
            ornCordR2_ = 0.155f;

            // Gravity: the loose cord ends gather where the loop dips lowest on the front-outer side
            Vec3 down{0.0f, -1.0f, 0.0f};
            Vec3 dLow = normalize(down - eDir * dot(down, eDir));              // downhill in the ring plane
            Vec3 dFwd = normalize(cross(dLow, eDir));                          // forward in the ring plane
            constexpr float kGather = 14.0f * DEG2RAD;
            Vec3 gather = ornCordC1_ + (dLow * std::cos(kGather) + dFwd * std::sin(kGather)) * 0.158f;

            // Outward radial of the left flank
            Vec3 nRad = normalize(Vec3{gather.x, 0.0f, gather.z - 0.160f});
            Vec3 n = normalize(nRad + Vec3{0.0f, 0.0f, 0.05f});
            Vec3 up{0.0f, 1.0f, 0.0f};
            Vec3 w = normalize(cross(up, n));

            static constexpr float KNOT_RA = 0.038f, KNOT_RB = 0.046f, KNOT_LEN = 0.092f;
            static constexpr float kClear = 0.013f;

            Vec3 hang{}, knotA{}, knotB{}, charmC{};
            float holeY = 0.0f;
            float off = 0.0f;
            for (int iter = 0; iter < 14; ++iter) {
                hang   = gather + nRad * off;
                knotA  = Vec3{hang.x, gather.y - 0.012f, hang.z};
                knotB  = Vec3{hang.x, knotA.y - KNOT_LEN, hang.z};
                holeY  = knotB.y - 0.050f;
                charmC = Vec3{hang.x, holeY - (CHARM_HH - 0.032f), hang.z} - n * 0.004f;

                // Distance from a sphere (p, r) to the plush body and the four feet (all in q-space)
                auto clearOf = [&](const Vec3& p, float r) -> float {
                    float d = evalBodySDF(p) - r;
                    for (int f = 0; f < 4; ++f) {
                        d = std::min(d, sdEllipsoid(p - footC_[f], footR_[f]) - r);
                    }
                    return d;
                };
                float minClear = 1e9f;
                for (int iu = -1; iu <= 1; ++iu) {
                    for (int iw = -1; iw <= 1; ++iw) {
                        for (int sn = -1; sn <= 1; sn += 2) {
                            Vec3 p = charmC + w * (CHARM_HW * iw) + up * (CHARM_HH * iu) + n * (CHARM_TH * sn);
                            minClear = std::min(minClear, clearOf(p, 0.0f));
                        }
                    }
                }
                minClear = std::min(minClear, clearOf(knotA, KNOT_RA));
                minClear = std::min(minClear, clearOf(lerp3(knotA, knotB, 0.5f), 0.5f * (KNOT_RA + KNOT_RB)));
                minClear = std::min(minClear, clearOf(knotB, KNOT_RB));
                minClear = std::min(minClear, clearOf(lerp3(gather, knotA, 0.75f), 0.016f));
                minClear = std::min(minClear, clearOf(Vec3{hang.x, knotB.y + 0.004f, hang.z}, 0.0115f));
                minClear = std::min(minClear, clearOf(Vec3{hang.x, holeY - 0.010f, hang.z}, 0.0115f));
                if (minClear >= kClear) break;
                off += std::max((kClear - minClear) * 1.05f + 0.002f, 0.003f);
            }

            ornKnotA_ = knotA;
            ornKnotB_ = knotB;
            ornStringA_ = Vec3{hang.x, knotB.y + 0.004f, hang.z};
            ornStringB_ = Vec3{hang.x, holeY - 0.008f, hang.z};
            charmBasis_ = {w, up, n};
            charmCenter_ = charmC;
            ornConnA_ = gather;
            ornConnB_ = knotA + Vec3{0.0f, 0.004f, 0.0f};
        }


        // ---- Tail fin anchor ----
        tailAnchor_ = pTailTip_;
        Vec3 tailBackDir = normalize(pTailTip_ - pRump_);
        Vec3 tFwd = -tailBackDir;
        Vec3 tRight = normalize(cross(Vec3{0, 1, 0}, tFwd));
        Vec3 tUp = normalize(cross(tFwd, tRight));
        tailBasis_ = {tRight, tUp, tFwd};

        // ---- Camera-Space Bounding Spheres ----
        auto toCam = [&](const Vec3& pLoc) -> Vec3 {
            Vec3 q{pLoc.x * stXZ, pLoc.y * sqY, pLoc.z * stXZ};
            return localToCam_.mul(q) + rootOffsetCam_;
        };
        float maxScale = std::max(sqY, stXZ);

        partSphCam_[0] = toCam(lerp3(Vec3{0.0f, 0.52f, -0.24f}, Vec3{0.0f, 0.86f, -0.04f}, longAmt_));
        partSphRad_[0] = lerpf(1.00f, 1.38f, longAmt_) * maxScale;

        partSphCam_[1] = toCam(hOff + Vec3{0.0f, 0.94f, 0.00f});
        partSphRad_[1] = 0.67f * maxScale;

        partSphCam_[2] = toCam(hOff + Vec3{0.375f, 0.470f, 0.040f});
        partSphRad_[2] = 0.450f * maxScale;

        partSphCam_[3] = toCam(lerp3(Vec3{0.0f, 0.83f, -0.54f}, Vec3{0.0f, 0.76f, -0.35f}, longAmt_));
        partSphRad_[3] = lerpf(0.34f, 0.30f, longAmt_) * maxScale;

        partSphCam_[4] = toCam(lerp3(Vec3{0.0f, 0.10f, 0.06f}, Vec3{0.0f, 0.55f, 0.20f}, longAmt_));
        partSphRad_[4] = lerpf(0.68f, 0.78f, longAmt_) * maxScale;

        partSphCam_[5] = toCam(tailAnchor_ + tailBasis_.mul(Vec3{0.0f, 0.01f, -0.11f}));
        partSphRad_[5] = 0.38f * maxScale;

        partSphCam_[6] = toCam(lerp3(Vec3{0.0f, 0.50f, -0.215f}, Vec3{0.0f, 0.40f, 0.03f}, longAmt_));
        partSphRad_[6] = 0.66f * maxScale;

        allSphereCam_ = toCam(lerp3(Vec3{0.0f, 0.58f, -0.20f}, Vec3{0.0f, 0.88f, -0.04f}, longAmt_));
        allSphereRad_ = lerpf(1.32f, 1.78f, longAmt_) * maxScale;

        charScreenCx_ = centerX_ + allSphereCam_.x * pxPerUnit_;
        charScreenCy_ = centerY_ - allSphereCam_.y * pxPerUnit_;
        charScreenRad_ = allSphereRad_ * pxPerUnit_;
    }

    // ---- Body SDF: big round plush head blending seamlessly into a tapering fish-dragon tail ----
    float evalBodySDF(const Vec3& q) const {
        Vec3 qh = q - pHead_;
        float dHead = sdEllipsoid(qh, {0.455f, 0.442f, 0.452f});
        float rRump = lerpf(0.228f, 0.245f, longAmt_);   // slope-matched to the tail cone in normal mode
        float dMid  = sdTaperedCapsule(q, pHead_, pMid_, 0.440f, 0.428f);
        float dRump = sdTaperedCapsule(q, pMid_, pRump_, 0.428f, rRump);
        float dTail = sdTaperedCapsule(q, pRump_, pTailTip_, rRump, 0.022f);

        float d = smin(dHead, dMid, 0.16f);
        d = smin(d, dRump, 0.16f);
        d = smin(d, dTail, 0.12f);

        if (longAmt_ < 0.95f) {
            float dFlat = smax(d, 0.046f - q.y, 0.12f);
            d = lerpf(dFlat, d, longAmt_);
        }
        return d * 0.94f;
    }

    // ---- All jade-teal head fins (big horns + crown V spikes + side leaf-ears) ----
    float evalHornsSDF(const Vec3& q, float& outGradT) const {
        float dMin = 1e6f, tMin = 0.0f;
        float dBlend = 1e6f;
        for (int i = 0; i < numHornCones_; ++i) {
            float t = 0.0f;
            float dc = sdTaperedCapsule(q, hornCones_[i].a, hornCones_[i].b, hornCones_[i].ra, hornCones_[i].rb, &t);
            if (dc < dMin) { dMin = dc; tMin = t; }
            dBlend = (i == 0) ? dc : smin(dBlend, dc, 0.045f);
        }
        outGradT = tMin;
        return dBlend;
    }

    // ---- Left-ear ornament: double red cord wraps + braided knot button + string + hanging charm ----
    // NOTE: must stay exact (no conservative ball bounds): the analytic outline/sticker pass relies on
    // accurate minDist for missed rays.
    float evalOrnamentSDF(const Vec3& q, uint8_t& outMat, float& outAux) const {
        // 1) Two snug red cord wraps around the left ear base
        float dC1 = sdTorusY(ornEarBasis_.mulT(q - ornCordC1_), ornCordR1_, 0.0190f);
        float dC2 = sdTorusY(ornEarBasis_.mulT(q - ornCordC2_), ornCordR2_, 0.0175f);
        float d = std::min(dC1, dC2);
        uint8_t mat = MAT_REDCORD;
        float aux = 0.0f;

        // 1b) Short red cord link from the ring gather point to the top of the knot
        float dConn = sdTaperedCapsule(q, ornConnA_, ornConnB_, 0.016f, 0.016f);
        if (dConn < d) { d = dConn; mat = MAT_REDCORD; aux = 0.0f; }

        // 2) Braided knot button (tapered barrel) at the outer-front side of the ear base
        float kt = 0.0f;
        float dKnot = sdTaperedCapsule(q, ornKnotA_, ornKnotB_, 0.041f, 0.049f, &kt);
        if (dKnot < d) { d = dKnot; mat = MAT_KNOT; aux = kt; }

        // 3) Thin red string from the knot tip down to the charm hole
        float dStr = sdTaperedCapsule(q, ornStringA_, ornStringB_, 0.0115f, 0.0115f);
        if (dStr < d) { d = dStr; mat = MAT_REDCORD; aux = 0.0f; }

        // 4) Hanging charm card
        Vec3 pt = charmBasis_.mulT(q - charmCenter_);
        float dTag = sdRoundBox(pt, {CHARM_HW, CHARM_HH, CHARM_TH}, 0.0055f);
        if (dTag < d) { d = dTag; mat = MAT_CHARM; aux = 0.0f; }

        outMat = mat;
        outAux = aux;
        return d;
    }

    // ---- Gold meander ribbon wrapped around the neck (single band, no black ring) ----
    void evalBeltsSDF(const Vec3& q, float dB, float& outD, uint8_t& outMat, float& outAux) const {
        constexpr float BZ = -0.170f, BHW = 0.052f, BOFF = 0.008f, BTH = 0.020f;
        // Ring axis blends from the vertical neck ring (normal) to a horizontal waist ring (long bean)
        float cy = lerpf(q.z - BZ, q.y - 0.455f, longAmt_);
        outD = smax(std::fabs(cy) - BHW, std::fabs(dB - BOFF) - BTH, 0.010f);
        outMat = MAT_BELT;
        outAux = cy;
    }

    // ---- Dorsal ridge spikes ----
    float evalSpikesSDF(const Vec3& q, float& outGradT) const {
        float d = 1e6f, tBest = 0.0f;
        for (int i = 0; i < numSpikeCones_; ++i) {
            float t = 0.0f;
            float dc = sdTaperedCapsule(q, spikeCones_[i].a, spikeCones_[i].b, spikeCones_[i].ra, spikeCones_[i].rb, &t);
            if (dc < d) { d = dc; tBest = t; }
        }
        outGradT = tBest;
        return d;
    }

    float evalFeetSDF(const Vec3& q) const {
        float d = 1e6f;
        for (int i = 0; i < 4; ++i) {
            float df = sdEllipsoid(q - footC_[i], footR_[i]);
            if (df < d) d = df;
        }
        return d;
    }

    // Fast tail-fin distance (3 jade leaf lobes fanning out at the tail tip, in tail-local space)
    float evalTailFinSDF(const Vec3& q) const {
        Vec3 pt = tailBasis_.mulT(q - tailAnchor_);
        float dUp  = sdTaperedCapsule(pt, {0.0f,  0.020f, 0.045f}, {0.0f,  0.215f, -0.085f}, 0.096f, 0.026f);
        float dLow = sdTaperedCapsule(pt, {0.0f, -0.015f, 0.045f}, {0.0f, -0.215f, -0.075f}, 0.092f, 0.028f);
        float dMid = sdTaperedCapsule(pt, {0.0f,  0.000f, 0.035f}, {0.0f, -0.012f, -0.190f}, 0.088f, 0.034f);
        return smin(smin(dUp, dLow, 0.045f), dMid, 0.045f);
    }

    // Evaluates closest part AND second-closest DIFFERENT material (for silky subpixel AA inner seams!)
    PartEval evalScene(const Vec3& pLocal, uint32_t partMask) const {
        Vec3 q{pLocal.x * invStXZ_, pLocal.y * invSqY_, pLocal.z * invStXZ_};

        PartEval best;
        auto consider = [&](float d, uint8_t m, float aux) {
            if (d < best.d) {
                if (best.mat != MAT_NONE && best.mat != m) {
                    best.d2 = best.d;
                    best.mat2 = best.mat;
                }
                best.d = d;
                best.mat = m;
                best.aux = aux;
            } else if (m != best.mat && d < best.d2) {
                best.d2 = d;
                best.mat2 = m;
            }
        };

        float dBq = 1e6f;
        if (partMask & (1u | 64u)) {
            dBq = evalBodySDF(q);
            if (partMask & 1u) consider(dBq * scaleComp_, MAT_BODY, 0.0f);
        }
        if (partMask & 2u) {
            // CRITICAL: compute evalHornsSDF BEFORE calling consider() (MSVC evaluates args right-to-left!)
            float g = 0.0f;
            float dH = evalHornsSDF(q, g) * scaleComp_;
            consider(dH, MAT_HORN, g);
        }
        if (partMask & 4u) {
            uint8_t mO = MAT_REDCORD; float aO = 0.0f;
            float dO = evalOrnamentSDF(q, mO, aO) * scaleComp_;
            consider(dO, mO, aO);
        }
        if (partMask & 8u) {
            float g = 0.0f;
            float dS = evalSpikesSDF(q, g) * scaleComp_;
            consider(dS, MAT_SPIKE, g);
        }
        if (partMask & 16u) {
            float dF = evalFeetSDF(q) * scaleComp_;
            consider(dF, MAT_FOOT, 0.0f);
        }
        if (partMask & 32u) {
            float dT = evalTailFinSDF(q) * scaleComp_;
            consider(dT, MAT_TAIL, 0.0f);
        }
        if (partMask & 64u) {
            float dLT = 1e6f, beltAux = 0.0f;
            uint8_t mLT = MAT_BELT;
            evalBeltsSDF(q, dBq, dLT, mLT, beltAux);
            consider(dLT * scaleComp_, mLT, beltAux);
        }
        return best;
    }

    // Fast single-part scalar distance for ultra-fast 3-tap normals (3x-4x fewer SDF evals!)
    float evalSinglePartDist(const Vec3& pLocal, uint8_t mat) const {
        Vec3 q{pLocal.x * invStXZ_, pLocal.y * invSqY_, pLocal.z * invStXZ_};
        switch (mat) {
            case MAT_BODY:  return evalBodySDF(q) * scaleComp_;
            case MAT_HORN:  { float g = 0.0f; return evalHornsSDF(q, g) * scaleComp_; }
            case MAT_REDCORD:
            case MAT_KNOT:
            case MAT_CHARM: { uint8_t m = 0; float a = 0.0f; return evalOrnamentSDF(q, m, a) * scaleComp_; }
            case MAT_SPIKE: { float g = 0.0f; return evalSpikesSDF(q, g) * scaleComp_; }
            case MAT_FOOT:  return evalFeetSDF(q) * scaleComp_;
            case MAT_TAIL:  return evalTailFinSDF(q) * scaleComp_;
            case MAT_CORD:
            case MAT_BELT: {
                float dB = evalBodySDF(q);
                float d = 1e6f, te = 0.0f; uint8_t m = 0;
                evalBeltsSDF(q, dB, d, m, te);
                return d * scaleComp_;
            }
            default:        return evalBodySDF(q) * scaleComp_;
        }
    }

    // Fast 3-tap forward-difference normal evaluated ONLY on the hit part (4x faster, mathematically exact!)
    Vec3 calcNormalFast(const Vec3& p, uint8_t mat, float d0) const {
        constexpr float e = 0.0035f;
        float nx = evalSinglePartDist({p.x + e, p.y, p.z}, mat) - d0;
        float ny = evalSinglePartDist({p.x, p.y + e, p.z}, mat) - d0;
        float nz = evalSinglePartDist({p.x, p.y, p.z + e}, mat) - d0;
        return normalize({nx, ny, nz});
    }

    float evalDistOnly(const Vec3& pLocal, uint32_t partMask) const {
        Vec3 q{pLocal.x * invStXZ_, pLocal.y * invSqY_, pLocal.z * invStXZ_};
        float best = 1e6f;
        float dBq = 1e6f;
        if (partMask & (1u | 64u)) {
            dBq = evalBodySDF(q);
            if (partMask & 1u) { float d = dBq * scaleComp_; if (d < best) best = d; }
        }
        if (partMask & 2u)  { float g = 0.0f; float d = evalHornsSDF(q, g) * scaleComp_; if (d < best) best = d; }
        if (partMask & 4u)  { uint8_t mo = 0; float ao = 0.0f; float d = evalOrnamentSDF(q, mo, ao) * scaleComp_; if (d < best) best = d; }
        if (partMask & 8u)  { float g = 0.0f; float d = evalSpikesSDF(q, g) * scaleComp_; if (d < best) best = d; }
        if (partMask & 16u) { float d = evalFeetSDF(q) * scaleComp_; if (d < best) best = d; }
        if (partMask & 32u) { float d = evalTailFinSDF(q) * scaleComp_; if (d < best) best = d; }
        if (partMask & 64u) { float d = 1e6f, te = 0.0f; uint8_t m = 0; evalBeltsSDF(q, dBq, d, m, te); d *= scaleComp_; if (d < best) best = d; }
        return best;
    }

    // Camera-Z invariant coarse pre-march
    bool traceCoarse(float cx, float cy, float& outHitZCam, float& outMinD) const {
        uint32_t mask = 0;
        float zFront = -1e6f, zBack = 1e6f;
        for (int i = 0; i < NUM_PARTS; ++i) {
            float dx = cx - partSphCam_[i].x;
            float dy = cy - partSphCam_[i].y;
            float r2 = dx * dx + dy * dy;
            float pr = partPadRad_[i] + invPxPerUnit_ * 2.5f;
            if (r2 <= pr * pr) {
                mask |= (1u << i);
                float hc = std::sqrt(pr * pr - r2);
                float pf = partSphCam_[i].z + hc;
                float pb = partSphCam_[i].z - hc;
                if (pf > zFront) zFront = pf;
                if (pb < zBack)  zBack  = pb;
            }
        }
        if (mask == 0) { outMinD = 1e6f; return false; }

        float tMax = (zFront - zBack) + 0.04f;
        Vec3 roLoc = camToLocal_.mul(Vec3{cx, cy, zFront} - rootOffsetCam_);

        float t = 0.0f, minD = 1e6f;
        for (int step = 0; step < 20; ++step) {
            float d = evalDistOnly(roLoc + rayDirLocal_ * t, mask);
            if (d < minD) minD = d;
            if (d < 0.005f) {
                outHitZCam = zFront - t;
                outMinD = 0.0f;
                return true;
            }
            t += d * 0.98f;
            if (t > tMax) break;
        }
        outMinD = minD;
        return false;
    }

    // Exact raymarcher with camera-Z seeding + 3-step analytical minDist refinement on missed rays!
    RayHit traceRay(float cx, float cy, float seedZCam, float outlinePadWorld, bool refineOutline) const {
        RayHit res;
        uint32_t mask = 0;
        float zFront = -1e6f, zBack = 1e6f;

        if (outlinePadWorld > 0.0f) {
            for (int i = 0; i < NUM_PARTS; ++i) {
                float dx = cx - partSphCam_[i].x;
                float dy = cy - partSphCam_[i].y;
                float r2 = dx * dx + dy * dy;
                if (r2 <= partPadRadSq_[i]) {
                    mask |= (1u << i);
                    float hc = std::sqrt(partPadRadSq_[i] - r2);
                    float pf = partSphCam_[i].z + hc;
                    float pb = partSphCam_[i].z - hc;
                    if (pf > zFront) zFront = pf;
                    if (pb < zBack)  zBack  = pb;
                }
            }
        } else {
            for (int i = 0; i < NUM_PARTS; ++i) {
                float dx = cx - partSphCam_[i].x;
                float dy = cy - partSphCam_[i].y;
                float r2 = dx * dx + dy * dy;
                float rsq = partSphRad_[i] * partSphRad_[i];
                if (r2 <= rsq) {
                    mask |= (1u << i);
                    float hc = std::sqrt(rsq - r2);
                    float pf = partSphCam_[i].z + hc;
                    float pb = partSphCam_[i].z - hc;
                    if (pf > zFront) zFront = pf;
                    if (pb < zBack)  zBack  = pb;
                }
            }
        }
        if (mask == 0) return res;

        float tMax = (zFront - zBack) + 0.04f;
        Vec3 roLoc = camToLocal_.mul(Vec3{cx, cy, zFront} - rootOffsetCam_);

        // Convert camera-Z seed cleanly to local ray distance t!
        float t = 0.0f;
        if (seedZCam < 1e5f && seedZCam < zFront) {
            t = clampf(zFront - seedZCam, 0.0f, tMax * 0.65f);
        }

        float minD = 1e6f;
        float tAtMin = t;
        // March using ultra-fast scalar evalDistOnly() (skips d2, horn gradient, tail atan2, tag edge!),
        // then call full evalScene() ONCE on hit!
        for (int step = 0; step < 48; ++step) {
            Vec3 p = roLoc + rayDirLocal_ * t;
            float d = evalDistOnly(p, mask);
            if (d < minD) {
                minD = d;
                tAtMin = t;
            }
            if (d < 0.0028f) {
                PartEval ev = evalScene(p, mask);
                res.hit = true;
                res.zCam = zFront - t;
                res.minDist = 0.0f;
                res.mat = ev.mat;
                res.otherMat = ev.mat2;
                res.seamDist = std::max(0.0f, ev.d2 - ev.d);
                res.mask = mask;
                res.aux = ev.aux;
                res.posLocal = p;
                res.normalLoc = calcNormalFast(p, ev.mat, ev.d);
                res.normalCam = normalize(localToCam_.mul(res.normalLoc));
                return res;
            }
            t += std::max(d * 0.96f, 0.006f);
            if (t > tMax) break;
        }

        // 2-step exact local minimum refinement around tAtMin -> mathematically smooth, zero-jaggy outer outline!
        if (refineOutline && minD < outlinePadWorld * 1.15f) {
            float stepR = std::max(minD * 0.70f, 0.012f);
            for (int r = 0; r < 2; ++r) {
                float tL = std::max(0.0f, tAtMin - stepR);
                float tR = std::min(tMax, tAtMin + stepR);
                float dL = evalDistOnly(roLoc + rayDirLocal_ * tL, mask);
                float dR = evalDistOnly(roLoc + rayDirLocal_ * tR, mask);
                if (dL < minD) { minD = dL; tAtMin = tL; }
                if (dR < minD) { minD = dR; tAtMin = tR; }
                stepR *= 0.45f;
            }
            if (minD < 0.0028f) {
                Vec3 p = roLoc + rayDirLocal_ * tAtMin;
                PartEval ev = evalScene(p, mask);
                res.hit = true;
                res.zCam = zFront - tAtMin;
                res.minDist = 0.0f;
                res.mat = ev.mat;
                res.otherMat = ev.mat2;
                res.seamDist = std::max(0.0f, ev.d2 - ev.d);
                res.mask = mask;
                res.aux = ev.aux;
                res.posLocal = p;
                res.normalLoc = calcNormalFast(p, ev.mat, ev.d);
                res.normalCam = normalize(localToCam_.mul(res.normalLoc));
                return res;
            }
        }

        res.minDist = minD;
        return res;
    }

    Vec3 calcNormal(const Vec3& p, uint32_t mask) const {
        constexpr float e = 0.0038f;
        const Vec3 k0{ 1, -1, -1};
        const Vec3 k1{-1, -1,  1};
        const Vec3 k2{-1,  1, -1};
        const Vec3 k3{ 1,  1,  1};
        Vec3 n = k0 * evalDistOnly(p + k0 * e, mask)
               + k1 * evalDistOnly(p + k1 * e, mask)
               + k2 * evalDistOnly(p + k2 * e, mask)
               + k3 * evalDistOnly(p + k3 * e, mask);
        return normalize(n);
    }

    static float sdSeg2D(const Vec2& p, const Vec2& a, const Vec2& b) {
        Vec2 pa = p - a, ba = b - a;
        float h = clampf(dot(pa, ba) / std::max(dot(ba, ba), 1e-6f), 0.0f, 1.0f);
        return length(pa - ba * h);
    }

    static float sdArc2D(const Vec2& p, const Vec2& c, float r, float a0, float a1) {
        Vec2 q = p - c;
        float a = std::atan2(q.y, q.x);
        float ac = clampf(a, a0, a1);
        Vec2 closest{c.x + r * std::cos(ac), c.y + r * std::sin(ac)};
        return length(p - closest);
    }

    Color3 evalBodyAlbedo(const Vec3& pLocal, const Vec3& nLocal, float aaWorld) const {
        Vec3 q{pLocal.x * invStXZ_, pLocal.y * invSqY_, pLocal.z * invStXZ_};
        Color3 col = COL_BODY_BASE;

        // ---- FRONT FACE DECALS (plush-print look on the big gray ball) ----
        Vec3 qh = q - pHead_;
        if (qh.z > 0.12f && nLocal.z > 0.18f) {
            float fx = qh.x * (1.0f / 0.455f);
            float fy = qh.y * (1.0f / 0.442f);
            if (pose_.expr == FaceExpr::Shock) {
                fy *= lerpf(1.0f, 1.0f / std::max(invSqY_, 0.65f), 0.95f) * 0.90f;
            }
            float aa = std::max(0.016f, aaWorld * 2.15f);
            float faceFade = smoothstep(0.16f, 0.32f, nLocal.z);
            float ax = std::fabs(fx);

            // Soft warm blush during happy hops
            if (pose_.blush > 0.01f) {
                Vec2 bq{(ax - 0.64f) / 0.17f, (fy - (-0.30f)) / 0.098f};
                float ba = (1.0f - smoothstep(0.42f, 1.05f, length(bq))) * pose_.blush * 0.40f * faceFade;
                col = lerpColor(col, COL_BLUSH, ba);
            }

            // Ink oval "brow-dot" eyebrows (grumpy-cute signature)
            {
                float browY = 0.335f;
                if (pose_.expr == FaceExpr::Happy)  browY = 0.385f;
                if (pose_.expr == FaceExpr::Shock)  browY = 0.430f;
                if (pose_.expr == FaceExpr::Pounce) browY = 0.300f;
                if (pose_.expr == FaceExpr::Sleep)  browY = 0.220f;
                else if (pose_.expr == FaceExpr::Default) browY = lerpf(0.250f, 0.335f, clampf(pose_.eyeOpen, 0.0f, 1.0f));

                Vec2 bp{(ax - 0.335f) / 0.080f, (fy - browY) / 0.112f};
                float dBrow = (length(bp) - 1.0f) * 0.080f;
                // bright cyan embroidered oval brows with a slightly darker stitched rim
                float bRim  = (1.0f - smoothstep(-aa, aa, std::fabs(dBrow) - 0.014f)) * faceFade;
                float bFill = (1.0f - smoothstep(-aa, aa, dBrow)) * faceFade;
                col = lerpColor(col, COL_BROW_EDGE, bRim * 0.88f);
                col = lerpColor(col, COL_BROW_BASE, bFill);
            }

            const float EX = 0.44f, EY = -0.155f, EW = 0.208f, EH = 0.286f, ER = 0.092f;
            float ex = ax - EX;
            float ey = fy - EY;

            switch (pose_.expr) {
                case FaceExpr::Default: {
                    // Big vermilion rounded-rectangle eyes under a heavy slanted upper lid
                    float open01 = clampf(pose_.eyeOpen, 0.0f, 1.0f);
                    float curLidY = lerpf(EY - 0.115f, EY + EH + 0.040f, open01);
                    float lidSlope = 0.30f;                       // outer end raised, inner end lowered
                    float lidAtX = curLidY + lidSlope * ex;

                    float qx = std::fabs(ex) - (EW - ER);
                    float qy = std::fabs(ey) - (EH - ER);
                    float dEye = length(Vec2{std::max(qx, 0.0f), std::max(qy, 0.0f)})
                               + std::min(std::max(qx, qy), 0.0f) - ER;
                    float dRed = std::max(dEye, fy - (lidAtX - 0.042f));
                    float redVis = faceFade * smoothstep(0.08f, 0.32f, open01);

                    // Ink rim, then red fill (covers inner rim half -> crisp AA outline)
                    col = lerpColor(col, COL_INK_DARK, (1.0f - smoothstep(-aa, aa, std::fabs(dRed) - 0.015f)) * redVis);
                    col = lerpColor(col, COL_EYE_RED, (1.0f - smoothstep(-aa, aa, dRed)) * redVis);

                    // Thick ink upper-lid bar
                    Vec2 pA{EX - EW - 0.050f, curLidY + lidSlope * (-EW - 0.050f)};
                    Vec2 pB{EX + EW + 0.060f, curLidY + lidSlope * ( EW + 0.060f)};
                    float dLid = sdSeg2D({ax, fy}, pA, pB) - 0.047f;
                    col = lerpColor(col, COL_INK_DARK, (1.0f - smoothstep(-aa, aa, dLid)) * faceFade);
                    break;
                }
                case FaceExpr::Blink: {
                    float dArc = sdArc2D({ax, fy}, {EX, EY - 0.045f}, 0.190f, 0.17f * PI, 0.83f * PI) - 0.040f;
                    col = lerpColor(col, COL_INK_DARK, (1.0f - smoothstep(-aa, aa, dArc)) * faceFade);
                    break;
                }
                case FaceExpr::Happy: {
                    float dArc = sdArc2D({ax, fy}, {EX, EY - 0.075f}, 0.200f, 0.20f * PI, 0.80f * PI) - 0.044f;
                    col = lerpColor(col, COL_INK_DARK, (1.0f - smoothstep(-aa, aa, dArc)) * faceFade);
                    break;
                }
                case FaceExpr::Pounce: {
                    float dTop = sdSeg2D({ex, ey}, {-0.160f, -0.010f}, {0.160f,  0.125f}) - 0.038f;
                    float dBot = sdSeg2D({ex, ey}, {-0.160f, -0.010f}, {0.160f, -0.145f}) - 0.038f;
                    col = lerpColor(col, COL_INK_DARK, (1.0f - smoothstep(-aa, aa, std::min(dTop, dBot))) * faceFade);
                    break;
                }
                case FaceExpr::Shock: {
                    float dCirc = length(Vec2{ex, ey}) - 0.215f;
                    float fillA = (1.0f - smoothstep(-aa, aa, dCirc)) * faceFade;
                    float ringA = (1.0f - smoothstep(-aa, aa, std::fabs(dCirc) - 0.030f)) * faceFade;
                    col = lerpColor(col, COL_BODY_LIT, fillA);
                    col = lerpColor(col, COL_INK_DARK, ringA);
                    for (int g = -1; g <= 1; ++g) {
                        float gx = g * 0.080f;
                        float dG = sdSeg2D({fx, fy}, {gx, 0.150f}, {gx, -0.080f}) - 0.017f;
                        col = lerpColor(col, COL_INK_DARK, (1.0f - smoothstep(-aa, aa, dG)) * faceFade * 0.92f);
                    }
                    break;
                }
                case FaceExpr::Sleep: {
                    float dArc = sdArc2D({ax, fy}, {EX, EY - 0.050f}, 0.188f, 0.16f * PI, 0.84f * PI) - 0.038f;
                    col = lerpColor(col, COL_INK_DARK, (1.0f - smoothstep(-aa, aa, dArc)) * faceFade);
                    break;
                }
            }

            // ---- Mouth: tiny pout "n" by default, open mouth when happy / shocked ----
            if (pose_.expr == FaceExpr::Happy) {
                float dm = (length(Vec2{fx / 0.118f, (fy - (-0.565f)) / 0.128f}) - 1.0f) * 0.118f;
                col = lerpColor(col, COL_INK_DARK, (1.0f - smoothstep(-aa, aa, std::fabs(dm) - 0.020f)) * faceFade * 0.95f);
                col = lerpColor(col, COL_TONGUE, (1.0f - smoothstep(-aa, aa, dm)) * faceFade);
            } else if (pose_.expr == FaceExpr::Shock) {
                float dTri = sdTriangle2D({fx, fy}, {0.0f, -0.455f}, {-0.105f, -0.665f}, {0.105f, -0.665f});
                col = lerpColor(col, COL_TONGUE, (1.0f - smoothstep(-aa, aa, dTri)) * faceFade);
                col = lerpColor(col, COL_INK_DARK, (1.0f - smoothstep(-aa, aa, std::fabs(dTri) - 0.020f)) * faceFade);
            } else {
                float dW = sdArc2D({fx, fy}, {0.0f, -0.630f}, 0.080f, 0.20f * PI, 0.80f * PI) - 0.026f;
                col = lerpColor(col, COL_INK_DARK, (1.0f - smoothstep(-aa, aa, dW)) * faceFade);
            }
        }

        return col;
    }

    Color3 shadeHit(const RayHit& h, float aaWorld, bool computeAO) const {
        Color3 base, lit, shad;
        bool isGlossyBead = false;

        switch (h.mat) {
            case MAT_BODY: {
                Color3 alb = evalBodyAlbedo(h.posLocal, h.normalLoc, aaWorld);
                float mx = std::max({alb.r, alb.g, alb.b});
                float mn = std::min({alb.r, alb.g, alb.b});
                float lum = alb.r * 0.3f + alb.g * 0.59f + alb.b * 0.11f;
                float sat = mx - mn;
                if (lum < 0.20f && sat < 0.12f) return alb; // ink decals stay flat & crisp
                base = alb;
                if (sat > 0.18f) {
                    // colored embroidery prints (vermilion eyes, cyan brows): keep hue, gentle shading
                    lit  = {std::min(1.0f, alb.r * 1.07f + 0.03f), std::min(1.0f, alb.g * 1.07f + 0.03f), std::min(1.0f, alb.b * 1.07f + 0.03f)};
                    shad = alb * Color3{0.80f, 0.79f, 0.82f};
                } else {
                    lit  = lerpColor(alb, COL_BODY_LIT, 0.36f);
                    shad = alb * Color3{0.66f, 0.70f, 0.755f};
                }
                break;
            }
            case MAT_HORN:
            case MAT_SPIKE: {
                float g = clampf(h.aux, 0.0f, 1.0f);
                base = lerpColor(COL_TEAL_BASE, COL_TEAL_TIP, g * 0.55f);
                lit  = COL_TEAL_LIT;
                shad = COL_TEAL_SHAD;
                break;
            }
            case MAT_FOOT:
            case MAT_TAIL:
                base = COL_TEAL_BASE; lit = COL_TEAL_LIT; shad = COL_TEAL_SHAD;
                break;
            case MAT_CORD:
                base = COL_CORD_BASE; lit = COL_CORD_LIT; shad = COL_CORD_SHAD;
                break;
            case MAT_REDCORD:
                base = COL_CORDRED_BASE; lit = COL_CORDRED_LIT; shad = COL_CORDRED_SHAD;
                break;
            case MAT_KNOT: {
                float kt = clampf(h.aux, 0.0f, 1.0f);
                float wrapA = 1.0f - smoothstep(0.050f, 0.100f, std::fabs(kt - 0.17f));
                float wrapB = 1.0f - smoothstep(0.050f, 0.100f, std::fabs(kt - 0.84f));
                float goldA = clampf(std::max(wrapA, wrapB), 0.0f, 1.0f);
                base = lerpColor(COL_KNOT_BASE, COL_KNOTGOLD_BASE, goldA);
                lit  = lerpColor(COL_KNOT_LIT,  COL_KNOTGOLD_LIT,  goldA);
                shad = lerpColor(COL_KNOT_SHAD, COL_KNOTGOLD_SHAD, goldA);
                break;
            }
            case MAT_CHARM: {
                // Hanging charm: cream upper field with coral zig-zag motif, coral red lower field
                Vec3 q{h.posLocal.x * invStXZ_, h.posLocal.y * invSqY_, h.posLocal.z * invStXZ_};
                Vec3 pt = charmBasis_.mulT(q - charmCenter_);
                float aaC = std::max(0.0055f, aaWorld * 1.15f);
                float split = smoothstep(-aaC, aaC, pt.y - CHARM_SPLIT_Y); // 1 = cream above split
                base = lerpColor(COL_CHARMRED_BASE, COL_CREAM_BASE, split);
                lit  = lerpColor(COL_CHARMRED_LIT,  COL_CREAM_LIT,  split);
                shad = lerpColor(COL_CHARMRED_SHAD, COL_CREAM_SHAD, split);

                float creamH = CHARM_HH - CHARM_SPLIT_Y;
                float ty = pt.y - CHARM_SPLIT_Y;
                float dTriA = sdTriangle2D({pt.x, ty}, {-CHARM_HW * 1.10f, creamH * 0.690f}, {-CHARM_HW * 0.06f, creamH * 0.510f}, {-CHARM_HW * 1.10f, creamH * 0.330f});
                float dTriB = sdTriangle2D({pt.x, ty}, { CHARM_HW * 1.10f, creamH * 0.410f}, { CHARM_HW * 0.06f, creamH * 0.230f}, { CHARM_HW * 1.10f, creamH * 0.050f});
                float motifA = (1.0f - smoothstep(-aaC, aaC, std::min(dTriA, dTriB))) * split;
                base = lerpColor(base, COL_CHARMOTIF, motifA);
                lit  = lerpColor(lit,  COL_CHARMOTIF, motifA);
                shad = lerpColor(shad, COL_CHARMOTIF, motifA);

                // punched hole at the top centre where the red string enters
                float dHole = length(Vec2{pt.x, pt.y - (CHARM_HH - 0.032f)}) - 0.013f;
                float holeA = 1.0f - smoothstep(-aaC, aaC, dHole);
                base = lerpColor(base, COL_BAND_INK, holeA);
                lit  = lerpColor(lit,  COL_BAND_INK, holeA);
                shad = lerpColor(shad, COL_BAND_INK, holeA);
                break;
            }
            case MAT_BELT: {
                base = COL_YEL_BASE; lit = COL_YEL_LIT; shad = COL_YEL_SHAD;
                // Greek-key ( Hui-wen ) meander decal printed along the gold ribbon
                Vec3 q{h.posLocal.x * invStXZ_, h.posLocal.y * invSqY_, h.posLocal.z * invStXZ_};
                float u = std::atan2(q.y - 0.50f, q.x) * 0.375f;
                float v = lerpf(q.z + 0.170f, q.y - 0.455f, longAmt_);
                const float P = 0.300f;
                float sKey = u - P * std::round(u / P);
                float aaK = std::max(0.0055f, aaWorld * 1.15f);
                float dKey = 1e6f;
                for (int rep = -1; rep <= 1; ++rep) {
                    float sx = sKey + rep * P;
                    dKey = std::min(dKey, sdSeg2D({sx, v}, {-0.138f, -0.050f}, {-0.138f,  0.050f}));
                    dKey = std::min(dKey, sdSeg2D({sx, v}, {-0.138f,  0.050f}, { 0.075f,  0.050f}));
                    dKey = std::min(dKey, sdSeg2D({sx, v}, { 0.075f,  0.050f}, { 0.075f, -0.012f}));
                    dKey = std::min(dKey, sdSeg2D({sx, v}, { 0.075f, -0.012f}, {-0.046f, -0.012f}));
                    dKey = std::min(dKey, sdSeg2D({sx, v}, {-0.046f, -0.012f}, {-0.046f,  0.018f}));
                    dKey = std::min(dKey, sdSeg2D({sx, v}, {-0.046f,  0.018f}, {-0.004f,  0.018f}));
                }
                float keyA = 1.0f - smoothstep(0.0072f - aaK, 0.0072f + aaK, dKey);
                base = lerpColor(base, COL_BAND_INK, keyA);
                lit  = lerpColor(lit,  COL_BAND_INK, keyA);
                shad = lerpColor(shad, COL_BAND_INK, keyA);
                break;
            }
            default:
                return COL_BODY_BASE;
        }

        float ndl = dot(h.normalLoc, lightDirLocal_);
        float wrap = clampf(ndl * 0.55f + 0.55f, 0.0f, 1.0f);
        float shadeBand = lerpf(wrap, smoothstep(0.18f, 0.78f, wrap), 0.45f);

        float ao = 1.0f;
        // Skip redundant AO eval when far from any other part (major speedup on smooth white body!)
        if (computeAO && h.seamDist < 0.22f && (h.mask & (h.mask - 1u)) != 0u) {
            float d1 = evalDistOnly(h.posLocal + h.normalLoc * 0.065f, h.mask);
            ao = clampf(0.50f + 0.50f * clampf(d1 / 0.065f, 0.0f, 1.0f), 0.54f, 1.0f);
        }

        float bellyAO = smoothstep(-0.85f, 0.25f, h.normalLoc.y);
        float totalLit = clampf(shadeBand * ao * lerpf(0.75f, 1.0f, bellyAO), 0.0f, 1.0f);

        Color3 c = (totalLit < 0.68f)
            ? lerpColor(shad, base, totalLit / 0.68f)
            : lerpColor(base, lit,  (totalLit - 0.68f) / 0.32f);

        float ndv = clampf(h.normalCam.z, 0.0f, 1.0f);
        float rim = std::pow(1.0f - ndv, 2.8f) * smoothstep(-0.2f, 0.7f, h.normalCam.y);
        c = lerpColor(c, lit, rim * (isGlossyBead ? 0.50f : 0.22f));

        if (isGlossyBead) {
            Vec3 halfV = normalize(lightDirLocal_ - rayDirLocal_);
            float spec = std::pow(clampf(dot(h.normalLoc, halfV), 0.0f, 1.0f), 32.0f);
            c = lerpColor(c, Color3{1.0f, 1.0f, 1.0f}, spec * 0.95f);
            // Smooth analytical crease between adjacent spherical beads (using grazing ndv on tiny sphere!)
            float beadEdge = smoothstep(0.42f, 0.12f, ndv) * 0.38f;
            c = lerpColor(c, COL_OUTLINE, beadEdge);
        }

        // Exact continuous SDF material-seam anti-aliased cel ink line (gated to true intersections only!)
        float seamWidth = std::max(0.011f, aaWorld * 1.25f);
        if (h.seamDist < seamWidth && h.otherMat != MAT_NONE) {
            // Compute normal of the second material to gate out parallel/tangent grazing surfaces!
            Vec3 n2 = calcNormalFast(h.posLocal, h.otherMat, h.seamDist);
            float ndot = dot(h.normalLoc, n2);
            if (ndot < 0.65f) {
                float normSep = std::max(length(h.normalLoc - n2), 0.35f);
                float trueSeam = h.seamDist / normSep;
                if (trueSeam < seamWidth) {
                    float seamA = (1.0f - smoothstep(0.0f, seamWidth, trueSeam)) * smoothstep(0.65f, 0.25f, ndot);
                    float strength = (h.mat == MAT_CORD || h.otherMat == MAT_CORD) ? 0.42f : 0.46f;
                    c = lerpColor(c, COL_OUTLINE, seamA * strength);
                }
            }
        }

        return c;
    }

    float evalGroundShadow(float cx, float cy, const ShuPose& pose) const {
        float hLift = clampf(pose.bounceY, 0.0f, 0.6f);
        float shrink = 1.0f - hLift * 0.42f;
        float sy = cy - (-0.05f);
        float rx = 0.70f * shrink * lerpf(1.0f, 0.72f, longAmt_);
        float ry = 0.26f * shrink;
        float r = std::hypot(cx / std::max(rx, 0.1f), sy / std::max(ry, 0.08f));
        float a = (1.0f - smoothstep(0.35f, 1.05f, r)) * (0.24f - hLift * 0.14f);
        return clampf(a, 0.0f, 0.28f);
    }

    float evalRainbowTrail(float cx, float cy, const ShuPose& pose, Color3& outCol) const {
        float dirX = -std::sin(pose.yaw);
        if (std::fabs(dirX) < 0.15f) dirX = -1.0f;
        dirX = dirX > 0.0f ? 1.0f : -1.0f;

        float tx = (cx - dirX * 0.15f) * dirX;
        if (tx < 0.0f || tx > 1.25f) return 0.0f;

        float wave = 0.06f * std::sin(tx * 7.5f - pose.fxPhase * 14.0f);
        float ty = cy - (0.38f + pose.bounceY * 0.7f + wave);
        float halfBand = 0.24f;
        if (std::fabs(ty) > halfBand) return 0.0f;

        float u = (ty + halfBand) / (2.0f * halfBand);
        static constexpr Color3 PASTEL[4] = {
            Color3::fromHex(0x98D8F5),
            Color3::fromHex(0xB8E6B0),
            Color3::fromHex(0xFBE482),
            Color3::fromHex(0xF8A8B8),
        };
        int band = std::clamp(static_cast<int>(u * 4.0f), 0, 3);
        outCol = PASTEL[band];

        float fadeX = smoothstep(0.0f, 0.15f, tx) * (1.0f - smoothstep(0.55f, 1.22f, tx));
        float fadeY = 1.0f - smoothstep(halfBand - 0.04f, halfBand, std::fabs(ty));
        return fadeX * fadeY * 0.78f;
    }

    float evalForegroundFx(float cx, float cy, const ShuPose& pose, Color3& outCol) const {
        float aa = invPxPerUnit_ * 1.4f;

        if (pose.fxShock > 0.05f) {
            Vec2 p{cx - 0.04f, cy - (1.16f + pose.bounceY)};
            if (std::fabs(p.x) < 0.45f && p.y > -0.10f && p.y < 0.45f) {
                float d1 = sdTriangle2D(p, {-0.26f, 0.04f}, {-0.13f, 0.02f}, {-0.30f, 0.28f});
                float d2 = sdTriangle2D(p, {-0.08f, 0.04f}, { 0.08f, 0.04f}, { 0.00f, 0.36f});
                float d3 = sdTriangle2D(p, { 0.13f, 0.02f}, { 0.26f, 0.04f}, { 0.30f, 0.28f});
                float dBurst = std::min({d1, d2, d3});
                float outerA = (1.0f - smoothstep(-aa, aa, dBurst - 0.036f)) * pose.fxShock;
                float inkA   = (1.0f - smoothstep(-aa, aa, dBurst - 0.016f)) * pose.fxShock;
                float fillA  = (1.0f - smoothstep(-aa, aa, dBurst)) * pose.fxShock;
                if (outerA > 0.01f) {
                    Color3 c = lerpColor(COL_STICKER, COL_OUTLINE, inkA / std::max(outerA, 1e-4f));
                    outCol = lerpColor(c, Color3::fromHex(0xF68C2E), fillA / std::max(outerA, 1e-4f));
                    return outerA;
                }
            }
        }

        if (pose.fxHearts > 0.05f) {
            for (int i = 0; i < 2; ++i) {
                float ph = std::fmod(pose.fxPhase * 0.75f + i * 0.5f, 1.0f);
                float hx = (i == 0 ? 0.62f : -0.58f) + 0.08f * std::sin(ph * TAU);
                float hy = 1.02f + ph * 0.52f;
                float hs = lerpf(0.06f, 0.11f, std::sin(ph * PI));
                Vec2 p{(cx - hx) / std::max(hs, 0.01f), (cy - hy) / std::max(hs, 0.01f)};
                p.x = std::fabs(p.x);
                float dHeart = (p.y + p.x > 1.0f)
                    ? (length(p - Vec2{0.25f, 0.75f}) - 0.353f)
                    : std::min(length(p - Vec2{0.0f, 1.0f}), length(p - Vec2{0.5f * std::max(p.x + p.y, 0.0f), 0.5f * std::max(p.x + p.y, 0.0f)})) * (p.x - p.y > 0.0f ? 1.0f : -1.0f);
                dHeart *= hs;
                float env = std::sin(ph * PI) * pose.fxHearts;
                float outA = (1.0f - smoothstep(-aa, aa, dHeart - 0.025f)) * env;
                float inA  = (1.0f - smoothstep(-aa, aa, dHeart)) * env;
                if (outA > 0.01f) {
                    outCol = lerpColor(COL_STICKER, Color3::fromHex(0xF07B8C), inA / std::max(outA, 1e-4f));
                    return outA;
                }
            }
        }

        if (pose.fxZzz > 0.05f) {
            for (int i = 0; i < 2; ++i) {
                float ph = std::fmod(pose.fxPhase * 0.42f + i * 0.5f, 1.0f);
                float zx = -0.34f - ph * 0.30f + 0.05f * std::sin(ph * TAU);
                float zy = 1.12f + ph * 0.46f;
                float s  = lerpf(0.060f, 0.115f, ph);
                Vec2 zp{cx - zx, cy - zy};
                float d1 = sdSeg2D(zp, {-s,  s}, { s,  s});
                float d2 = sdSeg2D(zp, { s,  s}, {-s, -s});
                float d3 = sdSeg2D(zp, {-s, -s}, { s, -s});
                float dz = std::min({d1, d2, d3}) - s * 0.24f;
                float env = std::sin(ph * PI) * pose.fxZzz;
                float outA = (1.0f - smoothstep(-aa, aa, dz - 0.026f)) * env;
                float inA  = (1.0f - smoothstep(-aa, aa, dz)) * env;
                if (outA > 0.01f) {
                    outCol = lerpColor(COL_STICKER, Color3::fromHex(0x3B53B8), inA / std::max(outA, 1e-4f));
                    return outA;
                }
            }
        }

        if (pose.fxSpark > 0.05f) {
            Vec2 sp{std::fabs(cx - 0.50f), std::fabs(cy - (1.04f + pose.bounceY))};
            float sz = 0.14f * pose.fxSpark;
            float dStar = (sp.x + sp.y - sz) * 0.707f;
            float dCross = std::min(std::max(sp.x - sz * 0.28f, sp.y - sz), std::max(sp.y - sz * 0.28f, sp.x - sz));
            float d = std::min(dStar, dCross);
            float outA = (1.0f - smoothstep(-aa, aa, d - 0.025f)) * pose.fxSpark;
            float inA  = (1.0f - smoothstep(-aa, aa, d)) * pose.fxSpark;
            if (outA > 0.01f) {
                outCol = lerpColor(COL_STICKER, COL_YEL_LIT, inA / std::max(outA, 1e-4f));
                return outA;
            }
        }

        return 0.0f;
    }
};

} // namespace shu
