// SPDX-License-Identifier: GPL-2.0-or-later
// NGX loader and parameter ABI adapted from DKB Recomp runtime/vk_dlss.c @ 4be07063
// (GPL-2.0-or-later), via ShadowOfTheColossus-PC @ 7184fb84 (GPL-2.0-or-later).
// HWAoI uses its existing temporal depth, jitter and camera vectors.
#include "vk_dlss.h"
#include "cfg.h"
#include "fps_profile.h"
#include "host.h"
#include <stdio.h>
#include <string.h>

int vk_dlss_wanted(void) {
    static int wanted = -1;
    if (wanted < 0) wanted = !strcmp(cfg_value("TOTK_TEMPORAL"), "dlss");
    return wanted;
}

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

typedef struct NgxParam NgxParam;
typedef struct NgxHandle NgxHandle;
typedef uint32_t NgxResult;
#define NGX_OK(r) ((r) == 1u)
enum { NGX_API = 0x15, NGX_SUPER_SAMPLING = 1 };
enum { NGX_HDR = 1 << 0, NGX_LOW_RES_MV = 1 << 1, NGX_DEPTH_INVERTED = 1 << 3, NGX_AUTO_EXPOSURE = 1 << 6 };
typedef struct {
    VkImageView view;
    VkImage image;
    VkImageSubresourceRange range;
    VkFormat format;
    uint32_t width, height, type;
    uint8_t read_write;
} NgxImage;
_Static_assert(sizeof(NgxImage) == 56, "NGX Vulkan image ABI");

static struct {
    HMODULE dll;
    NgxResult (*required)(unsigned *, const char ***, unsigned *, const char ***);
    NgxResult (*init)(unsigned long long, const wchar_t *, VkInstance, VkPhysicalDevice, VkDevice,
                      PFN_vkGetInstanceProcAddr, PFN_vkGetDeviceProcAddr, uint32_t, const void *);
    NgxResult (*caps)(NgxParam **);
    NgxResult (*alloc)(NgxParam **);
    NgxResult (*destroy)(NgxParam *);
    NgxResult (*create)(VkDevice, VkCommandBuffer, uint32_t, NgxParam *, NgxHandle **);
    NgxResult (*eval)(VkCommandBuffer, const NgxHandle *, const NgxParam *, void *);
    NgxResult (*release)(NgxHandle *);
    NgxResult (*shutdown)(VkDevice, unsigned *);
    unsigned instance_count, device_count;
    const char **instance_exts, **device_exts;
    NgxParam *params;
    VkDevice device;
    NgxHandle *feature;
    int failed;
} D;

// The driver builds this interface with MSVC, whose overload order differs from the MinGW C++ ABI.
static void *slot(NgxParam *p, int i) { return (*(void ***)p)[i]; }
static void set_ptr(NgxParam *p, const char *n, void *v) { ((void (*)(NgxParam *, const char *, void *))slot(p, 0))(p, n, v); }
static void set_i(NgxParam *p, const char *n, int v) { ((void (*)(NgxParam *, const char *, int))slot(p, 3))(p, n, v); }
static void set_u(NgxParam *p, const char *n, unsigned v) { ((void (*)(NgxParam *, const char *, unsigned))slot(p, 4))(p, n, v); }
static void set_f(NgxParam *p, const char *n, float v) { ((void (*)(NgxParam *, const char *, float))slot(p, 6))(p, n, v); }

static int fail(const char *reason, NgxResult result) {
    if (!D.failed) rt_log("dlss: %s (NGX %#x); using the game's renderer", reason, result);
    D.failed = 1;
    return 0;
}

static int model_dir(wchar_t dir[MAX_PATH + 16]) {
    DWORD n = GetModuleFileNameW(NULL, dir, MAX_PATH);
    wchar_t *cut = n && n < MAX_PATH ? wcsrchr(dir, L'\\') : NULL;
    if (!cut) return 0;
    wcscpy(cut + 1, L"nvngx_dlss.dll");
    DWORD attrs = GetFileAttributesW(dir);
    *cut = 0;
    return attrs != INVALID_FILE_ATTRIBUTES && !(attrs & FILE_ATTRIBUTE_DIRECTORY);
}

static int load_core(void) {
    wchar_t path[MAX_PATH + 16];
    if (!model_dir(path)) return fail("nvngx_dlss.dll is missing beside hwaoi.exe", 0);
    static const wchar_t *const keys[][2] = {
        {L"System\\CurrentControlSet\\Services\\nvlddmkm\\Parameters\\NGXCore", L"NGXPath"},
        {L"System\\CurrentControlSet\\Services\\nvlddmkm\\NGXCore", L"NGXPath"},
        {L"SOFTWARE\\NVIDIA Corporation\\Global\\NGXCore", L"FullPath"},
    };
    for (unsigned i = 0; i < sizeof keys / sizeof keys[0] && !D.dll; i++) {
        DWORD size = MAX_PATH * sizeof(wchar_t);
        if (RegGetValueW(HKEY_LOCAL_MACHINE, keys[i][0], keys[i][1], RRF_RT_REG_SZ, NULL, path, &size) == ERROR_SUCCESS) {
            wcscat(path, L"\\_nvngx.dll");
            D.dll = LoadLibraryExW(path, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
        }
    }
    if (!D.dll) return fail("NVIDIA's NGX core is unavailable", 0);
#define LOAD(field, symbol) (D.field = (__typeof__(D.field))(void *)GetProcAddress(D.dll, "NVSDK_NGX_VULKAN_" symbol))
    if (!LOAD(required, "RequiredExtensions") || !LOAD(init, "Init_Ext2") || !LOAD(caps, "GetCapabilityParameters") ||
        !LOAD(alloc, "AllocateParameters") || !LOAD(destroy, "DestroyParameters") || !LOAD(create, "CreateFeature1") ||
        !LOAD(eval, "EvaluateFeature") || !LOAD(release, "ReleaseFeature") || !LOAD(shutdown, "Shutdown1"))
        return fail("NVIDIA's NGX core is missing a Vulkan export", 0);
#undef LOAD
    NgxResult r = D.required(&D.instance_count, &D.instance_exts, &D.device_count, &D.device_exts);
    return NGX_OK(r) || fail("could not query required Vulkan extensions", r);
}

static int add_extension(const char *name, const char **names, uint32_t *n, uint32_t cap) {
    for (uint32_t i = 0; i < *n; i++) if (!strcmp(names[i], name)) return 1;
    if (*n == cap) return 0;
    names[(*n)++] = name;
    return 1;
}

static void add_extensions(const char **required, unsigned required_count, const VkExtensionProperties *have,
                           uint32_t count, const char **names, uint32_t *n, uint32_t cap) {
    uint32_t orig = *n;
    for (unsigned i = 0; i < required_count; i++) {
        uint32_t j = 0;
        while (j < count && strcmp(have[j].extensionName, required[i])) j++;
        if (j < count && add_extension(required[i], names, n, cap)) continue;
        *n = orig;
        rt_log("dlss: unavailable Vulkan extension %s", required[i]);
        fail("required Vulkan extension unavailable", 0);
        return;
    }
}

void vk_dlss_instance_exts(const char **names, uint32_t *n, uint32_t cap) {
    if (!vk_dlss_wanted() || D.failed || (!D.dll && !load_core())) return;
    VkExtensionProperties have[256];
    uint32_t count = sizeof have / sizeof have[0];
    VkResult r = vkEnumerateInstanceExtensionProperties(NULL, &count, have);
    if (r != VK_SUCCESS && r != VK_INCOMPLETE) {
        fail("could not enumerate Vulkan instance extensions", 0);
        return;
    }
    add_extensions(D.instance_exts, D.instance_count, have, count, names, n, cap);
}

void vk_dlss_device_exts(const VkExtensionProperties *have, uint32_t count, const char **names, uint32_t *n, uint32_t cap) {
    if (D.dll && !D.failed) add_extensions(D.device_exts, D.device_count, have, count, names, n, cap);
}

void vk_dlss_init(void) {
    if (!D.dll || D.failed) return;
    const VkCtx *c = vk_ctx();
    wchar_t dir[MAX_PATH + 16];
    if (c->props.vendorID != 0x10de || !model_dir(dir)) {
        fail("an NVIDIA GPU and local DLSS model are required", 0);
        return;
    }
    NgxResult r = D.init(231313132ull, dir, c->instance, c->phys, c->device, vkGetInstanceProcAddr,
                         vkGetDeviceProcAddr, NGX_API, NULL);
    if (!NGX_OK(r)) { fail("NGX initialisation failed", r); return; }
    D.device = c->device;
    NgxParam *caps = NULL;
    int available = 0;
    r = D.caps(&caps);
    if (NGX_OK(r) && caps) {
        ((NgxResult (*)(NgxParam *, const char *, int *))slot(caps, 11))(caps, "SuperSampling.Available", &available);
        D.destroy(caps);
    }
    if (!available) { fail("Super Resolution is unavailable on this device", r); return; }
    r = D.alloc(&D.params);
    if (!NGX_OK(r) || !D.params) { fail("could not allocate NGX parameters", r); return; }
    rt_log("dlss: NVIDIA NGX ready");
}

int vk_dlss_available(void) { return D.params && !D.failed; }

void vk_dlss_release(void *feature) {
    if (feature && D.feature == feature) D.release(D.feature), D.feature = NULL;
}

void vk_dlss_shutdown(void) {
    if (!D.device) return;
    vk_dlss_release(D.feature);
    if (D.params) D.destroy(D.params), D.params = NULL;
    unsigned left;
    D.shutdown(D.device, &left);
    D.device = VK_NULL_HANDLE;
}

void *vk_dlss_create(VkCommandBuffer cb, uint32_t w, uint32_t h, uint32_t ow, uint32_t oh, int hdr) {
    if (!vk_dlss_available() || w < 32 || h < 32 || w > ow || h > oh) return NULL;
    set_u(D.params, "CreationNodeMask", 1);
    set_u(D.params, "VisibilityNodeMask", 1);
    set_u(D.params, "Width", w);
    set_u(D.params, "Height", h);
    set_u(D.params, "OutWidth", ow);
    set_u(D.params, "OutHeight", oh);
    int quality = w == ow && h == oh ? 5 : w * 100 >= ow * 64 ? 2 : w * 100 >= ow * 55 ? 1 : 0;
    set_i(D.params, "PerfQualityValue", quality);
    set_i(D.params, "DLSS.Feature.Create.Flags", NGX_LOW_RES_MV | NGX_DEPTH_INVERTED | NGX_AUTO_EXPOSURE | (hdr ? NGX_HDR : 0));
    uint64_t start = kern_now_ns();
    NgxResult r = D.create(D.device, cb, NGX_SUPER_SAMPLING, D.params, &D.feature);
    uint64_t elapsed = kern_now_ns() - start;
    if (fps_profile_on) fps_profile_add(FPS_DLSS_CREATE, elapsed, 0);
    if (!NGX_OK(r) || !D.feature) {
        fail("could not create Super Resolution", r);
        return NULL;
    }
    rt_log("dlss: created %ux%u -> %ux%u%s in %.1f ms", w, h, ow, oh, hdr ? " (HDR)" : "", elapsed / 1e6);
    return D.feature;
}

int vk_dlss_dispatch(void *feature, VkCommandBuffer cb, const VkFfxDispatch *d, const VkImageView views[4]) {
    static const char *const names[] = {"Color", "Depth", "MotionVectors", "Output"};
    const VkFfxImage *in[] = {&d->color, &d->depth, &d->mv, &d->out};
    NgxImage images[4];
    if (!vk_dlss_available() || feature != D.feature) return 0;
    for (unsigned i = 0; i < 4; i++) {
        if (!views[i]) return fail("temporal image view unavailable", 0);
        images[i] = (NgxImage){views[i], in[i]->image, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
                               in[i]->format, in[i]->width, in[i]->height, 0, i == 3};
        set_ptr(D.params, names[i], &images[i]);
    }
    set_f(D.params, "Jitter.Offset.X", d->jx);
    set_f(D.params, "Jitter.Offset.Y", d->jy);
    set_i(D.params, "Reset", d->reset);
    set_f(D.params, "MV.Scale.X", 1.0f);
    set_f(D.params, "MV.Scale.Y", 1.0f);
    set_u(D.params, "DLSS.Render.Subrect.Dimensions.Width", d->color.width);
    set_u(D.params, "DLSS.Render.Subrect.Dimensions.Height", d->color.height);
    set_f(D.params, "DLSS.Pre.Exposure", 1.0f);
    set_f(D.params, "DLSS.Exposure.Scale", 1.0f);
    NgxResult r = D.eval(cb, feature, D.params, NULL);
    return NGX_OK(r) || fail("Super Resolution evaluation failed", r);
}
#else
int vk_dlss_available(void) { return 0; }
void vk_dlss_instance_exts(const char **names, uint32_t *n, uint32_t cap) {}
void vk_dlss_device_exts(const VkExtensionProperties *have, uint32_t count, const char **names, uint32_t *n, uint32_t cap) {}
void vk_dlss_init(void) {}
void vk_dlss_shutdown(void) {}
void *vk_dlss_create(VkCommandBuffer cb, uint32_t w, uint32_t h, uint32_t ow, uint32_t oh, int hdr) { return NULL; }
int vk_dlss_dispatch(void *feature, VkCommandBuffer cb, const VkFfxDispatch *d, const VkImageView views[4]) { return 0; }
void vk_dlss_release(void *feature) {}
#endif
