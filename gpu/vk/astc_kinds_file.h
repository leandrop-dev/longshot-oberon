// (longshot #3259) What the ASTC blocks of a content were found to be (all opaque vs alpha: RX_VK_ASTC_BC1),
// kept on disk for the next run (cache/longshot_astc_kinds.bin). The game makes the same textures every run,
// so known content skips scanning its ASTC blocks on subsequent boots (hashed once and shared with astc_reuse).
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace mkwvk::astc_kinds_file {

/// The file's head. The version goes up when what a block is found to be changes, so an old file is ignored cleanly.
constexpr uint32_t kMagic = 0x534b4e4b, kVersion = 1;
/// The most entries kept (~3 MB of file at most).
constexpr size_t kMax = 200000;

/// An entry: the alpha classification (0 = opaque, 1 = may have alpha) by content hash.
using Map = std::unordered_map<uint64_t, uint16_t>;

/// Read the file into `map` (merged into it); false and `map` untouched if missing, short, wrong version, or oversized.
inline bool load(const char* path, Map* map) {
    std::FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    uint32_t head[2] = {0, 0};
    uint64_t count = 0;
    std::vector<uint64_t> all;
    bool ok = std::fread(head, sizeof head, 1, f) == 1 && head[0] == kMagic && head[1] == kVersion &&
              std::fread(&count, sizeof count, 1, f) == 1 && count <= kMax;
    if (ok) {
        all.resize((size_t)count * 2);
        ok = !count || std::fread(all.data(), sizeof(uint64_t), all.size(), f) == all.size();
        ok = ok && std::fgetc(f) == EOF;
    }
    std::fclose(f);
    if (!ok) return false;
    for (size_t i = 0; i < all.size(); i += 2) (*map)[all[i]] = (uint16_t)all[i + 1];
    return true;
}

/// Write `map` atomically through a temp file beside `path`.
inline bool save(const char* path, const Map& map) {
    const std::string tmp = std::string(path) + ".tmp";
    std::FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return false;
    const uint32_t head[2] = {kMagic, kVersion};
    const uint64_t count = map.size();
    std::vector<uint64_t> all;
    all.reserve(map.size() * 2);
    for (const auto& [k, v] : map) all.push_back(k), all.push_back(v);
    bool ok = count <= kMax && std::fwrite(head, sizeof head, 1, f) == 1 && std::fwrite(&count, sizeof count, 1, f) == 1 &&
              (!count || std::fwrite(all.data(), sizeof(uint64_t), all.size(), f) == all.size());
    ok = std::fclose(f) == 0 && ok;
#ifdef _WIN32
    ok = ok && MoveFileExA(tmp.c_str(), path, MOVEFILE_REPLACE_EXISTING) != 0;
#else
    ok = ok && std::rename(tmp.c_str(), path) == 0;
#endif
    if (!ok) std::remove(tmp.c_str());
    return ok;
}

}  // namespace mkwvk::astc_kinds_file
