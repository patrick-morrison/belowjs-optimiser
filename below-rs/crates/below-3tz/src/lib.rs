//! `below-3tz`: Zero-dependency pure-Rust 3D Tiles 1.1 (`.3tz`) tiler, LBVH, HLOD DAG scheduler,
//! hardware-accelerated CRC-32, RFC 1321 MD5, and STORE ZIP archive reader/writer.
//!
//! Compiles to both native multi-threaded targets (`std::thread::scope`) and `wasm32-unknown-unknown`
//! (`+simd128`).

pub mod archive;
pub mod bvh;
pub mod crc32;
pub mod hlod;
pub mod md5;
pub mod tileset;
pub mod untile;

pub use archive::{
    ArchiveDirectory, ArchiveEntry, ArchiveEntryMeta, ArchiveWriteOptions, ArchiveWriteStats,
    INDEX_FILENAME, MemoryArchiveReader, SeekArchiveReader, TILESET_FILENAME,
    build_3tz_bytes, build_3tz_index_buffer, normalize_3tz_path, write_3tz_to_writer,
};
#[cfg(not(target_arch = "wasm32"))]
pub use archive::{FileArchiveReader, TilesetSource};
pub use bvh::{Bounds3, BvhNode, BvhOptions, BvhPrimRef, SpatialBvh, build_spatial_bvh, morton_code_30};
pub use crc32::{Crc32Hasher, crc32};
pub use hlod::{
    EncodedTile, HlodBuildOutput, HlodOptions, PrimSlice, SimplifiedTile, SourcePrim,
    SourceTexture, TextureMode, TileCodec, TileProcessor, TileStat, build_hlod_tiles,
    compact_slice, compute_slices_bounds, count_slices_triangles, merge_child_slices,
    write_hlod_to_3tz,
};
pub use md5::{compare_md5_index_keys, md5, md5_hex};
pub use tileset::{
    IDENTITY_MAT4, Refine, SelectOptions, SelectedTile, TileNode, Tileset,
    Y_UP_TO_Z_UP_TRANSFORM, Z_UP_TO_Y_UP_TRANSFORM, compute_normal_matrix3, is_identity_mat4,
    mul_mat4, select_tiles,
};
pub use untile::{
    DecodedTilePrim, MergedPrimGroup, MergedTexture, TileTextureRef, UntileOutput,
    resolve_tile_uri, transform_prim_in_place, untile_parallel,
};
