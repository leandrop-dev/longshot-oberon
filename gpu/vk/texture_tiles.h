// (longshot #1603, 09a20cd6) CPU upload of complete 64-byte by 8-row NS2 GOBs.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

namespace mkwvk::texture_tiles {
inline bool unswizzle(std::span<uint8_t> dest, std::span<const uint8_t> src,
                      uint64_t pitch, uint32_t height, uint32_t tile_height) {
    if (!pitch || pitch % 64 || !height || height % 8 || tile_height > 5 || pitch > dest.size() / height)
        return false;
    const std::size_t columns = std::size_t(pitch / 64);
    const std::size_t rows = height / 8;
    const std::size_t rows_per_block = std::size_t{1} << tile_height;
    const std::size_t padded_rows = (rows + rows_per_block - 1) / rows_per_block * rows_per_block;
    if (columns > src.size() / padded_rows / 512) return false;

    // (2026-12-02, TILE_SEQ_WC) Iterate line outer, x inner so writes to write-combined staging memory (dest)
    // are 100% contiguous and sequential across each row instead of striding by pitch (which flushed Zen 2's
    // WC fill buffers on every 64-byte GOB and aliased L1 sets when pitch is a power of two).
    for (std::size_t y = 0; y < rows; ++y) {
        const std::size_t top = y & ~(rows_per_block - 1);
        const std::size_t base_gob = top * columns + (y - top);
        for (std::size_t line = 0; line < 8; ++line) {
            uint8_t* dst_row = dest.data() + (y * 8 + line) * pitch;
            const std::size_t line_off = (line & 3) * 16 + (line >> 2) * 128;
            for (std::size_t x = 0; x < columns; ++x) {
                const uint8_t* row = src.data() + (base_gob + x * rows_per_block) * 512 + line_off;
                uint8_t* d = dst_row + x * 64;
                std::memcpy(d, row, 16);
                std::memcpy(d + 16, row + 64, 16);
                std::memcpy(d + 32, row + 256, 16);
                std::memcpy(d + 48, row + 320, 16);
            }
        }
    }
    return true;
}
} // namespace mkwvk::texture_tiles
