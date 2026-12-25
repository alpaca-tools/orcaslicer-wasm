// A small cache of free blocks per thread, in front of dlmalloc.
//
// dlmalloc has one lock for the whole heap, so with eight threads the parallel steps of a slice took
// longer than with one. mimalloc has a heap per thread instead, but what one thread frees no other can
// use: a model that needs 0.7 GB with one thread ran into the 4 GB limit. This keeps dlmalloc's compact
// heap and takes its lock once per batch: every thread holds at most 64 KB per size.
//
// Emscripten's malloc and free are weak, so these replace them. Blocks are ordinary dlmalloc blocks:
// realloc, calloc, memalign and Emscripten's own code go on using dlmalloc directly.
#include <malloc.h>
#include <stddef.h>
#include <stdint.h>

void* emscripten_builtin_malloc(size_t);
void emscripten_builtin_free(void*);
void** independent_comalloc(size_t, size_t*, void**);
size_t bulk_free(void**, size_t);

#define SMALL 256u   // up to here one list per 16 bytes, beyond it four per doubling
#define LARGEST 32768u
#define LISTS (16 + 4 * 7)
#define HELD_BYTES 65536u
#define BATCH 32

typedef struct Block { struct Block* next; } Block;
static _Thread_local struct { Block* first; uint32_t count; } lists[LISTS];

// The list for blocks of at least n bytes; *size is what its blocks are allocated with.
static inline unsigned list_for(size_t n, size_t* size)
{
    if (n <= SMALL) {
        const unsigned i = n ? (unsigned)((n - 1) >> 4) : 0;
        *size = (i + 1) << 4;
        return i;
    }
    const unsigned top = 31 - __builtin_clz((unsigned)n - 1); // n in (2^top, 2^(top+1)]
    const unsigned step = ((unsigned)n - 1 - (1u << top)) >> (top - 2);
    *size = (1u << top) + ((size_t)(step + 1) << (top - 2));
    return 16 + 4 * (top - 8) + step;
}

// The list a block with n usable bytes can serve: the largest whose blocks need no more than that.
static inline int list_of(size_t n)
{
    if (n < 16) return -1;
    if (n < SMALL + 64) return (int)((n > SMALL ? SMALL : n) >> 4) - 1;
    const unsigned top = 31 - __builtin_clz((unsigned)n);
    const unsigned step = ((unsigned)n - (1u << top)) >> (top - 2);
    return 16 + 4 * ((int)top - 8) + (int)step - 1;
}

void* malloc(size_t n)
{
    if (n > LARGEST) return emscripten_builtin_malloc(n);
    size_t size;
    const unsigned i = list_for(n, &size);
    Block* b = lists[i].first;
    if (__builtin_expect(b != NULL, 1)) {
        lists[i].first = b->next;
        lists[i].count--;
        return b;
    }
    if (size > 1024) return emscripten_builtin_malloc(size);
    size_t sizes[BATCH];
    void* blocks[BATCH];
    const unsigned batch = size <= 256 ? BATCH : 8;
    for (unsigned k = 0; k < batch; k++) sizes[k] = size;
    if (!independent_comalloc(batch, sizes, blocks)) return emscripten_builtin_malloc(size);
    for (unsigned k = batch - 1; k > 0; k--) {
        b = (Block*)blocks[k];
        b->next = lists[i].first;
        lists[i].first = b;
    }
    lists[i].count += batch - 1;
    return blocks[0];
}

static void give_back(unsigned i, uint32_t n)
{
    void* blocks[64];
    while (n && lists[i].first) {
        unsigned k = 0;
        while (k < 64 && k < n && lists[i].first) {
            blocks[k++] = lists[i].first;
            lists[i].first = lists[i].first->next;
        }
        lists[i].count -= k;
        n -= k;
        bulk_free(blocks, k);
    }
}

void free(void* p)
{
    if (!p) return;
    const size_t n = malloc_usable_size(p);
    const int i = n <= LARGEST + 4096 ? list_of(n) : -1;
    if (i < 0 || i >= LISTS) { emscripten_builtin_free(p); return; }
    ((Block*)p)->next = lists[i].first;
    lists[i].first = (Block*)p;
    if (++lists[i].count * n > HELD_BYTES && lists[i].count > 4) give_back((unsigned)i, lists[i].count / 2);
}

// For a thread that ends: its lists would be lost with it.
void cs_thread_cache_flush(void)
{
    for (unsigned i = 0; i < LISTS; i++) give_back(i, UINT32_MAX);
}
