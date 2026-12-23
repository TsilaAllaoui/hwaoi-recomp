#pragma once

#include "vk_ffx.h"

int vk_dlss_wanted(void);
int vk_dlss_available(void);
void vk_dlss_instance_exts(const char **names, uint32_t *n, uint32_t cap);
void vk_dlss_device_exts(const VkExtensionProperties *have, uint32_t count, const char **names,
                         uint32_t *n, uint32_t cap);
void vk_dlss_init(void);
void vk_dlss_shutdown(void);
void *vk_dlss_create(VkCommandBuffer cb, uint32_t w, uint32_t h, uint32_t ow, uint32_t oh, int hdr);
int vk_dlss_dispatch(void *feature, VkCommandBuffer cb, const VkFfxDispatch *d, const VkImageView views[4]);
void vk_dlss_release(void *feature);
