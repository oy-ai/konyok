// SPDX-License-Identifier: Apache-2.0

// stb_image v2.30 (public domain / MIT, vendored from llama.cpp 0.9.0 vendor/stb), static, behind
// konyok_media_* entry points: the decoder llama.cpp's mtmd uses (mtmd_helper_bitmap_init_from_buf).
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#if defined(_MSC_VER)
#define THREAD_LOCAL __declspec(thread)
#else
#define THREAD_LOCAL __thread
#endif

// The memory of one decode on this thread. Every block starts with its size, 16 bytes to keep the alignment.
#define PREFIX 16
static THREAD_LOCAL size_t bytes_held, bytes_most;

static void *limited_malloc(size_t size) {
    if (bytes_held > bytes_most || size > bytes_most - bytes_held) return NULL;
    char *block = malloc(size + PREFIX);
    if (!block) return NULL;
    memcpy(block, &size, sizeof size);
    bytes_held += size;
    return block + PREFIX;
}

static void limited_free(void *p) {
    if (!p) return;
    char *block = (char *)p - PREFIX;
    size_t size;
    memcpy(&size, block, sizeof size);
    bytes_held -= size;
    free(block);
}

static void *limited_realloc(void *p, size_t size) {
    size_t before = 0;
    if (p) memcpy(&before, (char *)p - PREFIX, sizeof before);
    void *moved = limited_malloc(size);
    if (!moved) return NULL;
    if (p) memcpy(moved, p, before < size ? before : size);
    limited_free(p);
    return moved;
}

#define STBI_MALLOC(size) limited_malloc(size)
#define STBI_REALLOC(p, size) limited_realloc(p, size)
#define STBI_FREE(p) limited_free(p)
#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_STATIC
#define STBI_NO_STDIO
#include "stb_image.h"

// Decodes to RGB8. The size in the header is checked against `most_pixels` first: a file outside it returns NULL with that
// size in x and y. The decoder may take what such an image needs, `most_bytes` at the most: per pixel up to 8 bytes of raw
// samples, twice while a buffer grows, their coefficients and the converted copies, sides rounded up to a block.
unsigned char *konyok_media_load(const unsigned char *buf, int len, int *x, int *y, size_t most_pixels, size_t most_bytes) {
    int comp;
    bytes_held = 0;
    bytes_most = (size_t)1 << 20;
    if (!stbi_info_from_memory(buf, len, x, y, &comp)) {
        *x = *y = 0;
    } else if (*x < 1 || *y < 1 || (size_t)*x * (size_t)*y > most_pixels) {
        return NULL;
    }
    size_t need = ((size_t)*x + 32) * ((size_t)*y + 32) * 40 + (size_t)len * 4 + ((size_t)1 << 20);
    bytes_held = 0;
    bytes_most = need < most_bytes ? need : most_bytes;
    return stbi_load_from_memory(buf, len, x, y, &comp, 3);
}
void konyok_media_stbi_image_free(void *p) { stbi_image_free(p); }
const char *konyok_media_stbi_failure_reason(void) { return stbi_failure_reason(); }
