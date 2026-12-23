// nn::nfp (amiibo) with one virtual NFC reader. F7 (gfx_window_win.c) puts an amiibo dump on it; the tag stays until
// the game stops detection after reading it, as if lifted off. HWAoI imports only detection, Mount, GetTagInfo and
// GetModelInfo, so only the dump's plain-text bytes are used (UID and the amiibo ID at 0x54): no keys, no writes.
// The states, results and the 0x58-byte TagInfo / 0x40-byte ModelInfo follow the nfp service, as the SDK passes the
// game's handle and buffers through to it (sdk+0x4ff360, sdk+0x4ff570).
#include <string.h>

#include "host.h"
#include "ov.h"
#include "platform/platform.h"

#define NFP_R_DEVICE_NOT_FOUND RT_RESULT(115, 64)
#define NFP_R_INVALID_ARGUMENT RT_RESULT(115, 65)
#define NFP_R_WRONG_DEVICE_STATE RT_RESULT(115, 73)
#define NFP_HANDLE 1ull

enum { DEV_INIT, DEV_SEARCHING, DEV_FOUND, DEV_REMOVED, DEV_MOUNTED, DEV_UNAVAILABLE, DEV_FINALIZED };

static PlatMutex lock = PLAT_MUTEX_INIT;
static int initialized, device, placed;
static uint64_t activate_ev, deactivate_ev;
static uint8_t tag_info[0x58], model_info[0x40];

// 0 unless d is an NTAG215 amiibo dump (532, 540 or 572 bytes): capability container F1 10 FF EE at page 3 and the
// amiibo ID's last byte 02. Model fields as the service returns them: character id in tag byte order, variant, figure
// type, then the big-endian model number little-endian, then the series.
static int amiibo_parse(const uint8_t *d, size_t n, uint8_t tag[0x58], uint8_t model[0x40]) {
    if (n < 532 || n > 572 || d[12] != 0xf1 || d[13] != 0x10 || d[14] != 0xff || d[15] != 0xee || d[0x5b] != 0x02)
        return 0;
    memset(tag, 0, 0x58);
    memcpy(tag, d, 3);       // 7-byte UID: page 0 without its check byte, then page 1
    memcpy(tag + 3, d + 4, 4);
    tag[10] = 7;
    tag[0x20] = 1;           // NfcProtocol TypeA
    tag[0x24] = 2;           // TagType Type2
    memset(model, 0, 0x40);
    memcpy(model, d + 0x54, 4);
    model[4] = d[0x59];
    model[5] = d[0x58];
    model[6] = d[0x5a];
    return 1;
}

int nfp_place_tag(const uint8_t *dump, size_t n) {
    uint8_t tag[0x58], model[0x40];
    if (!amiibo_parse(dump, n, tag, model)) return 0;
    plat_mutex_lock(&lock);
    memcpy(tag_info, tag, sizeof tag);
    memcpy(model_info, model, sizeof model);
    placed = 1;
    uint64_t ev = 0;
    if (device == DEV_SEARCHING) {
        device = DEV_FOUND;
        ev = activate_ev;
    }
    plat_mutex_unlock(&lock);
    if (ev) kern_signal_system_event(ev);
    rt_log("nfp: amiibo %02x%02x%02x%02x%02x%02x%02x%02x on the reader%s", dump[0x54], dump[0x55], dump[0x56], dump[0x57],
           dump[0x58], dump[0x59], dump[0x5a], dump[0x5b], ev ? "" : "; the game reads it when it next scans");
    return 1;
}

static int handle_ok(const uint64_t *h) { return h && *h == NFP_HANDLE; }

static void ov_initialize(Cpu *c) {
    plat_mutex_lock(&lock);
    initialized = 1;
    device = DEV_INIT;
    activate_ev = deactivate_ev = 0;
    plat_mutex_unlock(&lock);
    ret_x(c, 0);
}

static void ov_finalize(Cpu *c) {
    plat_mutex_lock(&lock);
    initialized = 0;
    device = DEV_FINALIZED;
    activate_ev = deactivate_ev = 0;
    plat_mutex_unlock(&lock);
    ret_x(c, 0);
}

static void ov_state(Cpu *c) { ret_x(c, (uint64_t)initialized); }

// Result ListDevices(DeviceHandle *out, int *count, int max)
static void ov_list(Cpu *c) {
    uint64_t *out = arg_p(c, 0);
    int32_t *count = arg_p(c, 1);
    if (!out || !count || (int32_t)arg_x(c, 2) < 1) { ret_x(c, NFP_R_INVALID_ARGUMENT); return; }
    out[0] = NFP_HANDLE;
    *count = 1;
    ret_x(c, 0);
}

// Result AttachAvailabilityChangeEvent(os::SystemEventType *event)
static void ov_availability(Cpu *c) {
    uint64_t ev = arg_x(c, 0);
    if (!ev) rt_fatal("nn::nfp::AttachAvailabilityChangeEvent: null event");
    kern_bind_system_event(c, ev, 0);
    ret_x(c, 0);
}

// DeviceState GetDeviceState(const DeviceHandle &)
static void ov_device_state(Cpu *c) {
    plat_mutex_lock(&lock);
    int s = device;
    plat_mutex_unlock(&lock);
    ret_x(c, handle_ok(arg_p(c, 0)) ? (uint64_t)s : DEV_UNAVAILABLE);
}

// Result GetNpadId(uint32_t *out, const DeviceHandle &)
static void ov_npad(Cpu *c) {
    uint32_t *out = arg_p(c, 0);
    if (!handle_ok(arg_p(c, 1))) { ret_x(c, NFP_R_DEVICE_NOT_FOUND); return; }
    if (!out) { ret_x(c, NFP_R_INVALID_ARGUMENT); return; }
    *out = 0;   // player 1
    ret_x(c, 0);
}

// Result Attach(De)activateEvent(os::SystemEventType *event, const DeviceHandle &): auto-clear, as the SDK attaches
// them (sdk+0x4fd83c), and made again on every call since the game may have destroyed the previous one
static void attach(Cpu *c, uint64_t *slot, const char *name) {
    uint64_t ev = arg_x(c, 0);
    if (!ev) rt_fatal("nn::nfp::%s: null event", name);
    if (!handle_ok(arg_p(c, 1))) { ret_x(c, NFP_R_DEVICE_NOT_FOUND); return; }
    kern_rebind_system_event(c, ev, 1);
    plat_mutex_lock(&lock);
    *slot = ev;
    plat_mutex_unlock(&lock);
    ret_x(c, 0);
}
static void ov_attach_activate(Cpu *c) { attach(c, &activate_ev, "AttachActivateEvent"); }
static void ov_attach_deactivate(Cpu *c) { attach(c, &deactivate_ev, "AttachDeactivateEvent"); }

// Result StartDetection(const DeviceHandle &): a tag placed before this is found at once
static void ov_start(Cpu *c) {
    if (!handle_ok(arg_p(c, 0))) { ret_x(c, NFP_R_DEVICE_NOT_FOUND); return; }
    plat_mutex_lock(&lock);
    int s = device;
    uint64_t ev = 0;
    if (s == DEV_INIT || s == DEV_REMOVED) {
        device = placed ? DEV_FOUND : DEV_SEARCHING;
        if (placed) ev = activate_ev;
    }
    plat_mutex_unlock(&lock);
    if (s != DEV_INIT && s != DEV_REMOVED) { ret_x(c, NFP_R_WRONG_DEVICE_STATE); return; }
    if (ev) kern_signal_system_event(ev);
    else rt_log("nfp: the game is scanning for an amiibo; press F7 to choose a dump");
    ret_x(c, 0);
}

// Result StopDetection(const DeviceHandle &): a found tag counts as lifted off, so the next scan waits for F7 again
static void ov_stop(Cpu *c) {
    if (!handle_ok(arg_p(c, 0))) { ret_x(c, NFP_R_DEVICE_NOT_FOUND); return; }
    plat_mutex_lock(&lock);
    uint64_t ev = 0;
    if (device == DEV_FOUND || device == DEV_MOUNTED) {
        placed = 0;
        ev = deactivate_ev;
    }
    if (initialized) device = DEV_INIT;
    plat_mutex_unlock(&lock);
    if (ev) kern_signal_system_event(ev);
    ret_x(c, 0);
}

// The device must be in state a or b, else WrongDeviceState; then it moves to `to` (-1: stays) and n bytes of src go
// to out.
static void step(Cpu *c, int handle_arg, int a, int b, int to, void *out, const void *src, size_t n) {
    if (!handle_ok(arg_p(c, handle_arg))) { ret_x(c, NFP_R_DEVICE_NOT_FOUND); return; }
    plat_mutex_lock(&lock);
    int ok = device == a || device == b;
    if (ok && to >= 0) device = to;
    if (ok && out) memcpy(out, src, n);
    plat_mutex_unlock(&lock);
    ret_x(c, ok ? 0 : NFP_R_WRONG_DEVICE_STATE);
}
// Result Mount(const DeviceHandle &, ModelType, MountTarget) / Unmount(const DeviceHandle &)
static void ov_mount(Cpu *c) { step(c, 0, DEV_FOUND, DEV_FOUND, DEV_MOUNTED, NULL, NULL, 0); }
static void ov_unmount(Cpu *c) { step(c, 0, DEV_MOUNTED, DEV_MOUNTED, DEV_FOUND, NULL, NULL, 0); }
// Result GetTagInfo(TagInfo *, const DeviceHandle &): found or mounted; GetModelInfo(ModelInfo *, ...): mounted
static void ov_tag_info(Cpu *c) {
    if (!arg_p(c, 0)) { ret_x(c, NFP_R_INVALID_ARGUMENT); return; }
    step(c, 1, DEV_FOUND, DEV_MOUNTED, -1, arg_p(c, 0), tag_info, sizeof tag_info);
}
static void ov_model_info(Cpu *c) {
    if (!arg_p(c, 0)) { ret_x(c, NFP_R_INVALID_ARGUMENT); return; }
    step(c, 1, DEV_MOUNTED, DEV_MOUNTED, -1, arg_p(c, 0), model_info, sizeof model_info);
}

HOST_OVERRIDE("_ZN2nn3nfp10InitializeEv", ov_initialize);
HOST_OVERRIDE("_ZN2nn3nfp8FinalizeEv", ov_finalize);
HOST_OVERRIDE("_ZN2nn3nfp8GetStateEv", ov_state);
HOST_OVERRIDE("_ZN2nn3nfp11ListDevicesEPNS0_12DeviceHandleEPii", ov_list);
HOST_OVERRIDE("_ZN2nn3nfp29AttachAvailabilityChangeEventEPNS_2os15SystemEventTypeE", ov_availability);
HOST_OVERRIDE("_ZN2nn3nfp14GetDeviceStateERKNS0_12DeviceHandleE", ov_device_state);
HOST_OVERRIDE("_ZN2nn3nfp9GetNpadIdEPjRKNS0_12DeviceHandleE", ov_npad);
HOST_OVERRIDE("_ZN2nn3nfp19AttachActivateEventEPNS_2os15SystemEventTypeERKNS0_12DeviceHandleE", ov_attach_activate);
HOST_OVERRIDE("_ZN2nn3nfp21AttachDeactivateEventEPNS_2os15SystemEventTypeERKNS0_12DeviceHandleE", ov_attach_deactivate);
HOST_OVERRIDE("_ZN2nn3nfp14StartDetectionERKNS0_12DeviceHandleE", ov_start);
HOST_OVERRIDE("_ZN2nn3nfp13StopDetectionERKNS0_12DeviceHandleE", ov_stop);
HOST_OVERRIDE("_ZN2nn3nfp5MountERKNS0_12DeviceHandleENS0_9ModelTypeENS0_11MountTargetE", ov_mount);
HOST_OVERRIDE("_ZN2nn3nfp7UnmountERKNS0_12DeviceHandleE", ov_unmount);
HOST_OVERRIDE("_ZN2nn3nfp10GetTagInfoEPNS0_7TagInfoERKNS0_12DeviceHandleE", ov_tag_info);
HOST_OVERRIDE("_ZN2nn3nfp12GetModelInfoEPNS0_9ModelInfoERKNS0_12DeviceHandleE", ov_model_info);
