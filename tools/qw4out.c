/* Shared .qw4 container writer. See qw4out.h for the contract.
 *
 * The layout written here is byte-for-byte the one gguf2qw4.c has always
 * produced (and src/container.c reads): 48-byte header, metadata text,
 * 128-byte directory entries, data region 64-byte aligned, tensors in
 * plan order each starting on a 64-byte boundary, then the two blobs.
 * Offsets are 64-bit throughout: a container is tens of GB, and on
 * Windows a 32-bit long ftell returns -1 past 2 GB, which once silently
 * stopped the alignment padding and shifted every later tensor.
 */
#include "qw4out.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifdef _WIN32
#define QSEEK _fseeki64
#define QTELL _ftelli64
#else
#define QSEEK fseeko
#define QTELL ftello
#endif

_Static_assert(sizeof(qw4_disk_hdr) == 48, "qw4_disk_hdr must be 48 bytes");
_Static_assert(sizeof(qw4_tensor_hdr) == 128, "qw4_tensor_hdr must be 128 bytes");

uint64_t qw4out_row_bytes(int dtype, uint32_t cols)
{
    switch (dtype) {
    case QT_F32: return (uint64_t)cols * 4;
    case QT_F16: return (uint64_t)cols * 2;
    case QT_Q8:  return cols % QT_Q8_BLOCK ? 0 : (uint64_t)(cols / QT_Q8_BLOCK) * QT_Q8_BYTES;
    case QT_Q4:  return cols % QT_Q4_BLOCK ? 0 : (uint64_t)(cols / QT_Q4_BLOCK) * QT_Q4_BYTES;
    case QT_Q8H: return cols % QT_Q8_BLOCK ? 0 : (uint64_t)(cols / QT_Q8_BLOCK) * QT_Q8H_BYTES;
    case QT_Q4H: return cols % QT_Q4_BLOCK ? 0 : (uint64_t)(cols / QT_Q4_BLOCK) * QT_Q4H_BYTES;
    default:     return 0;
    }
}

uint64_t qw4out_tensor_bytes(int dtype, uint32_t cols, uint64_t rows)
{
    return rows * qw4out_row_bytes(dtype, cols);
}

/* fp32 -> fp16, round-to-nearest-even. Scales are finite (amax-derived,
 * floored by the caller), but the conversion is complete: subnormals,
 * overflow to inf and NaN payloads follow IEEE. */
static uint16_t f32_to_half_rn(float f)
{
    uint32_t x, sign, mant, hm;
    int exp;
    memcpy(&x, &f, 4);
    sign = (x >> 16) & 0x8000u;
    exp = (int)((x >> 23) & 0xFFu) - 112;
    mant = x & 0x7FFFFFu;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u | (mant ? 0x200u : 0u));
    if (exp <= 0) {
        int shift;
        uint32_t rem, halfway;
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        shift = 14 - exp;
        hm = mant >> shift;
        rem = mant & ((1u << shift) - 1u);
        halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (hm & 1u))) hm++;
        return (uint16_t)(sign | hm);
    }
    hm = mant >> 13;
    if ((mant & 0x1FFFu) > 0x1000u || ((mant & 0x1FFFu) == 0x1000u && (hm & 1u))) {
        hm++;
        if (hm & 0x400u) {
            hm = 0;
            if (++exp >= 31) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (hm & 0x3FFu));
}

static float half_to_f32_w(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    int32_t e2 = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FFu, bits;
    float f;
    if (e2 == 0) {
        if (mant == 0) bits = sign;
        else {
            e2 = 1;
            while (!(mant & 0x400u)) { mant <<= 1; e2--; }
            mant &= 0x3FFu;
            bits = sign | ((uint32_t)(e2 + 112) << 23) | (mant << 13);
        }
    } else if (e2 == 31) bits = sign | 0x7F800000u | (mant << 13);
    else bits = sign | ((uint32_t)(e2 + 112) << 23) | (mant << 13);
    memcpy(&f, &bits, 4);
    return f;
}

/* the requantisation rules, copied from gguf2qw4.c's requant_row so both
 * converters emit identical blocks for identical f32 rows */
int qw4out_requant_row_checked(uint8_t *dst, const float *src, int cols, int dtype)
{
    int b, j;
    if (dtype != QT_F32 && dtype != QT_Q8 && dtype != QT_Q4 &&
        dtype != QT_Q8H && dtype != QT_Q4H) return -1;
    /* NaN/Inf would take the (int) quantiser casts into UB and silently
     * write garbage blocks; refuse the row instead (frontier audit 1.7) */
    for (j = 0; j < cols; j++)
        if (!isfinite(src[j])) return -1;
    if (dtype == QT_F32) { memcpy(dst, src, (size_t)cols * 4); return 0; }
    if (cols % 32) { memset(dst, 0, (size_t)qw4out_row_bytes(dtype, (uint32_t)cols)); return 0; }
    for (b = 0; b < cols / 32; b++) {
        const float *row = src + (size_t)b * 32;
        float amax = 0.0f, d;
        for (j = 0; j < 32; j++) {
            float v = row[j] < 0 ? -row[j] : row[j];
            if (v > amax) amax = v;
        }
        if (dtype == QT_Q8) {
            uint8_t *o = dst + (size_t)b * 36;
            d = amax / 127.0f;
            if (d == 0.0f) d = 1e-8f;
            memcpy(o, &d, 4);
            for (j = 0; j < 32; j++) {
                float v = row[j] / d;
                int q = (int)(v + (v >= 0 ? 0.5f : -0.5f));
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                ((int8_t *)(o + 4))[j] = (int8_t)q;
            }
        } else if (dtype == QT_Q8H) {
            /* f16 scale: quantise against the ROUNDED scale (what the
             * reader will decode), not the f32 ideal, so the stored
             * scale error does not also shift every value. */
            uint8_t *o = dst + (size_t)b * QT_Q8H_BYTES;
            uint16_t sh;
            d = amax / 127.0f;
            if (d == 0.0f) d = 1e-8f;
            sh = f32_to_half_rn(d);
            d = half_to_f32_w(sh);
            if (d == 0.0f) { sh = 1; d = half_to_f32_w(sh); }
            memcpy(o, &sh, 2);
            for (j = 0; j < 32; j++) {
                float v = row[j] / d;
                int q = (int)(v + (v >= 0 ? 0.5f : -0.5f));
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                ((int8_t *)(o + 2))[j] = (int8_t)q;
            }
        } else if (dtype == QT_Q4H) {
            uint8_t *o = dst + (size_t)b * QT_Q4H_BYTES;
            uint16_t sh;
            d = amax / 7.0f;
            if (d == 0.0f) d = 1e-8f;
            sh = f32_to_half_rn(d);
            d = half_to_f32_w(sh);
            if (d == 0.0f) { sh = 1; d = half_to_f32_w(sh); }
            memcpy(o, &sh, 2);
            for (j = 0; j < 16; j++) {
                float v0 = row[j] / d, v1 = row[j + 16] / d;
                int lo = (int)(v0 + (v0 >= 0 ? 0.5f : -0.5f));
                int hi = (int)(v1 + (v1 >= 0 ? 0.5f : -0.5f));
                if (lo > 7) lo = 7;
                if (lo < -8) lo = -8;
                if (hi > 7) hi = 7;
                if (hi < -8) hi = -8;
                o[2 + j] = (uint8_t)((lo + 8) | ((hi + 8) << 4));
            }
        } else {
            uint8_t *o = dst + (size_t)b * 20;
            d = amax / 7.0f;
            if (d == 0.0f) d = 1e-8f;
            memcpy(o, &d, 4);
            for (j = 0; j < 16; j++) {
                float v0 = row[j] / d, v1 = row[j + 16] / d;
                int lo = (int)(v0 + (v0 >= 0 ? 0.5f : -0.5f));
                int hi = (int)(v1 + (v1 >= 0 ? 0.5f : -0.5f));
                if (lo > 7) lo = 7;
                if (lo < -8) lo = -8;
                if (hi > 7) hi = 7;
                if (hi < -8) hi = -8;
                o[4 + j] = (uint8_t)((lo + 8) | ((hi + 8) << 4));
            }
        }
    }
    return 0;
}

void qw4out_requant_row(uint8_t *dst, const float *src, int cols, int dtype)
{
    (void)qw4out_requant_row_checked(dst, src, cols, dtype);
}

struct qw4out {
    FILE    *f;
    uint64_t *off;       /* ntensors + 2 planned offsets */
    int      nt;         /* excluding the two blobs */
    int      next_idx;   /* item qw4out_next() will pad to */
    uint64_t file_size;
};

/* 4 KiB tensor alignment (frontier audit 3.3): costs <1 MiB of padding
 * per container and lets a future unbuffered expert read start on a
 * page boundary. The loader only trusts directory offsets, so this is
 * compatible with older 64B-aligned containers. */
static uint64_t align_up(uint64_t v) { return (v + 4095) & ~(uint64_t)4095; }

static int pad_to(qw4out *w, uint64_t want)
{
    uint8_t zero[64] = {0};
    long long pos = (long long)QTELL(w->f);
    if (pos < 0) return -1;
    while ((uint64_t)pos < want) {
        size_t n = (size_t)(want - (uint64_t)pos);
        if (n > sizeof(zero)) n = sizeof(zero);
        if (fwrite(zero, 1, n, w->f) != n) return -1;
        pos += (long long)n;
    }
    return 0;
}

uint64_t qw4out_layout(const qw4out_tensor *tensors, int ntensors,
                       size_t meta_len, uint64_t vocab_bytes,
                       uint64_t merges_bytes, uint64_t *offsets_out,
                       uint64_t *data_off_out)
{
    uint64_t data_off = align_up(48 + (uint64_t)meta_len +
                                 (uint64_t)(ntensors + 2) * 128);
    uint64_t off = 0;
    int i;
    for (i = 0; i < ntensors; i++) {
        if (offsets_out) offsets_out[i] = data_off + off;
        off += align_up(qw4out_tensor_bytes(tensors[i].dtype, tensors[i].cols,
                                            tensors[i].rows));
    }
    if (offsets_out) offsets_out[ntensors] = data_off + off;
    off += align_up(vocab_bytes);
    if (offsets_out) offsets_out[ntensors + 1] = data_off + off;
    off += align_up(merges_bytes);
    if (data_off_out) *data_off_out = data_off;
    return data_off + off;
}

qw4out *qw4out_open_ex(const char *path, const char *meta, size_t meta_len,
                       const qw4out_tensor *tensors, int ntensors,
                       uint64_t vocab_bytes, uint64_t merges_bytes,
                       uint32_t version)
{
    qw4out *w;
    qw4_disk_hdr h;
    uint64_t data_off;
    int i;

    if (!path || ntensors < 0 || (ntensors && !tensors)) return NULL;
    for (i = 0; i < ntensors; i++) {
        if (!tensors[i].name || strlen(tensors[i].name) > QW4_NAME_MAX - 1) {
            fprintf(stderr, "qw4out: tensor name too long: %s\n",
                    tensors[i].name ? tensors[i].name : "(null)");
            return NULL;
        }
        if (!qw4out_row_bytes(tensors[i].dtype, tensors[i].cols)) {
            fprintf(stderr, "qw4out: bad cols/dtype for %s (cols %u, dtype %d)\n",
                    tensors[i].name, tensors[i].cols, tensors[i].dtype);
            return NULL;
        }
    }

    w = (qw4out *)calloc(1, sizeof(*w));
    if (!w) return NULL;
    w->off = (uint64_t *)calloc((size_t)ntensors + 2, sizeof(uint64_t));
    if (!w->off) { free(w); return NULL; }
    w->nt = ntensors;
    /* pad the metadata to 8 bytes so the directory's uint64 fields are
     * aligned in the file (strict-alignment readers); the stored
     * meta_len includes the zero pad, which the loader's key search
     * harmlessly scans past */
    uint64_t meta_padded = ((uint64_t)meta_len + 7) & ~(uint64_t)7;
    w->file_size = qw4out_layout(tensors, ntensors, (size_t)meta_padded, vocab_bytes,
                                  merges_bytes, w->off, &data_off);

    w->f = fopen(path, "wb");
    if (!w->f) { free(w->off); free(w); return NULL; }
    setvbuf(w->f, NULL, _IOFBF, 8 << 20);

    memset(&h, 0, sizeof(h));
    memcpy(h.magic, "QW4C", 4);
    h.version = version;
    h.n_tensors = (uint32_t)(ntensors + 2);
    h.hdr_bytes = 128;
    h.meta_len = meta_padded;
    h.meta_off = 48;
    h.tensor_hdr_off = 48 + meta_padded;
    h.data_off = data_off;
    if (fwrite(&h, 1, sizeof(h), w->f) != sizeof(h)) goto fail;
    if (meta_len && fwrite(meta, 1, meta_len, w->f) != meta_len) goto fail;
    if (pad_to(w, 48 + meta_padded) != 0) goto fail;

    for (i = 0; i < ntensors + 2; i++) {
        qw4_tensor_hdr th;
        memset(&th, 0, sizeof(th));
        if (i < ntensors) {
            size_t nl = strlen(tensors[i].name);
            memcpy(th.name, tensors[i].name, nl);
            th.dtype = (uint32_t)tensors[i].dtype;
            th.ndim = 2;
            th.shape[0] = tensors[i].cols;
            th.shape[1] = tensors[i].rows;
            th.offset = w->off[i];
            th.nbytes = qw4out_tensor_bytes(tensors[i].dtype, tensors[i].cols,
                                             tensors[i].rows);
        } else if (i == ntensors) {
            memcpy(th.name, "__vocab", 8);
            th.dtype = QT_RAW;
            th.ndim = 1;
            th.shape[0] = vocab_bytes;
            th.offset = w->off[i];
            th.nbytes = vocab_bytes;
        } else {
            memcpy(th.name, "__merges", 9);
            th.dtype = QT_RAW;
            th.ndim = 1;
            th.shape[0] = merges_bytes;
            th.offset = w->off[i];
            th.nbytes = merges_bytes;
        }
        if (fwrite(&th, 1, sizeof(th), w->f) != sizeof(th)) goto fail;
    }
    return w;

fail:
    fclose(w->f);
    free(w->off);
    free(w);
    return NULL;
}

qw4out *qw4out_open(const char *path, const char *meta, size_t meta_len,
                    const qw4out_tensor *tensors, int ntensors,
                    uint64_t vocab_bytes, uint64_t merges_bytes)
{
    return qw4out_open_ex(path, meta, meta_len, tensors, ntensors,
                          vocab_bytes, merges_bytes, QW4_VERSION);
}

int qw4out_next(qw4out *w)
{
    if (!w || w->next_idx > w->nt + 1) return -1;
    if (pad_to(w, w->off[w->next_idx]) != 0) return -1;
    w->next_idx++;
    return 0;
}

int qw4out_write(qw4out *w, const void *buf, size_t n)
{
    if (!w || !buf) return -1;
    return fwrite(buf, 1, n, w->f) == n ? 0 : -1;
}

int qw4out_write_u32(qw4out *w, uint32_t v)
{
    return qw4out_write(w, &v, 4);
}

uint64_t qw4out_offset(const qw4out *w, int tensor_idx)
{
    if (!w || tensor_idx < 0 || tensor_idx > w->nt + 1) return 0;
    return w->off[tensor_idx];
}

uint64_t qw4out_file_size(const qw4out *w)
{
    return w ? w->file_size : 0;
}

int qw4out_close(qw4out *w)
{
    int rc = 0;
    if (!w) return -1;
    if (pad_to(w, w->file_size) != 0) rc = -1;
    if (fclose(w->f) != 0) rc = -1;
    free(w->off);
    free(w);
    return rc;
}
