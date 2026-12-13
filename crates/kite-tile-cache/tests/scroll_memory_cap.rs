//! Heap-profiled 500-page scroll simulation proving `SlidingWindowTileCache`
//! enforces its `48 MiB` default cap without ever allocating full-document RGBA buffers.

#![expect(
    clippy::expect_used,
    reason = "Integration tests use expect with descriptive failure messages"
)]

#[cfg(not(miri))]
#[global_allocator]
static ALLOC: dhat::Alloc = dhat::Alloc;

#[cfg(not(miri))]
use kite_core_types::{DEFAULT_CACHE_BUDGET_BYTES, DEFAULT_WINDOW_RADIUS};
#[cfg(not(miri))]
use kite_tile_cache::{
    PageIndex, RenderPreset, SlidingWindowTileCache, TileBitmap, TileKey, TILE_BYTES_RGBA8,
    TILE_SIZE_PX,
};

#[cfg(not(miri))]
fn full_tile(fill: u8) -> TileBitmap {
    TileBitmap::new(TILE_SIZE_PX, TILE_SIZE_PX, vec![fill; TILE_BYTES_RGBA8])
        .expect("512x512 RGBA8 tile dimensions are valid")
}

#[cfg(not(miri))]
fn scroll_workload() {
    const TOTAL_PAGES: PageIndex = 500;
    const BASE_TILES_X: u16 = 2;
    const BASE_TILES_Y: u16 = 2;
    const ZOOM_TILES_X: u16 = 3;
    const ZOOM_TILES_Y: u16 = 4;

    let _profiler = dhat::Profiler::builder().testing().build();

    let mut cache = SlidingWindowTileCache::default();
    assert_eq!(
        cache.max_bytes(),
        DEFAULT_CACHE_BUDGET_BYTES,
        "default cache budget must be 48 MiB"
    );

    let mut cumulative_inserted_bytes: u64 = 0;

    for page in 0..TOTAL_PAGES {
        // Evict pages outside [page - 2, page + 2] as the viewport advances.
        let _ = cache.evict_outside_window(1, page, page, DEFAULT_WINDOW_RADIUS);

        // Insert 2x2 full 1 MiB tiles at 100% zoom for the active page and prefetch window.
        let window_end = (page + DEFAULT_WINDOW_RADIUS).min(TOTAL_PAGES - 1);
        for target_page in page..=window_end {
            let fill = u8::try_from(target_page % 251).unwrap_or(0);
            for ty in 0..BASE_TILES_Y {
                for tx in 0..BASE_TILES_X {
                    let key = TileKey {
                        doc_id: 1,
                        page_index: target_page,
                        tile_x: tx,
                        tile_y: ty,
                        zoom_pct: 100,
                        preset: RenderPreset::TypedAcademic,
                    };
                    if cache.peek(&key).is_none() {
                        let inserted = cache.insert(key, full_tile(fill));
                        assert!(inserted, "1 MiB tile must fit in 48 MiB budget");
                        cumulative_inserted_bytes = cumulative_inserted_bytes
                            .saturating_add(u64::try_from(TILE_BYTES_RGBA8).unwrap_or(0));
                    }
                    assert!(
                        cache.current_bytes() <= DEFAULT_CACHE_BUDGET_BYTES,
                        "cache.current_bytes() ({}) exceeded 48 MiB cap ({DEFAULT_CACHE_BUDGET_BYTES}) on page {page}",
                        cache.current_bytes(),
                    );
                }
            }
        }

        // Every 20th page, zoom to 150% (3x4 = 12 tiles) via atomic stale-zoom replacement
        // so both stale-zoom eviction and FIFO capacity eviction are stressed under load.
        if page % 20 == 0 {
            let zoom_fill = u8::try_from((page + 17) % 251).unwrap_or(1);
            for ty in 0..ZOOM_TILES_Y {
                for tx in 0..ZOOM_TILES_X {
                    let key = TileKey {
                        doc_id: 1,
                        page_index: page,
                        tile_x: tx,
                        tile_y: ty,
                        zoom_pct: 150,
                        preset: RenderPreset::TypedAcademic,
                    };
                    let inserted = cache.insert_and_replace_stale_zoom(key, full_tile(zoom_fill));
                    assert!(inserted, "1 MiB zoomed tile must fit in 48 MiB budget");
                    cumulative_inserted_bytes = cumulative_inserted_bytes
                        .saturating_add(u64::try_from(TILE_BYTES_RGBA8).unwrap_or(0));
                    assert!(
                        cache.current_bytes() <= DEFAULT_CACHE_BUDGET_BYTES,
                        "cache.current_bytes() ({}) exceeded 48 MiB cap during zoom on page {page}",
                        cache.current_bytes(),
                    );
                }
            }
        }
    }

    let min_expected_cumulative = u64::from(TOTAL_PAGES)
        * u64::from(BASE_TILES_X)
        * u64::from(BASE_TILES_Y)
        * u64::try_from(TILE_BYTES_RGBA8).unwrap_or(0);
    assert!(
        cumulative_inserted_bytes >= min_expected_cumulative,
        "expected >= {min_expected_cumulative} cumulative bytes decoded, got {cumulative_inserted_bytes}"
    );

    let peak_stats = dhat::HeapStats::get();
    // Peak live heap must stay bounded near the 48 MiB cap (allowing small HashMap/VecDeque
    // metadata + transient single-tile allocation headroom), nowhere near the ~2+ GiB full doc.
    let heap_ceiling = DEFAULT_CACHE_BUDGET_BYTES + 2 * TILE_BYTES_RGBA8;
    dhat::assert!(
        peak_stats.max_bytes <= heap_ceiling,
        "dhat peak live heap ({} bytes) exceeded bounded ceiling ({heap_ceiling} bytes)",
        peak_stats.max_bytes
    );
    dhat::assert!(
        peak_stats.total_bytes >= min_expected_cumulative,
        "dhat total_bytes ({}) should reflect full 500-page allocation churn (>= {min_expected_cumulative})",
        peak_stats.total_bytes
    );

    cache.clear();
    drop(cache);

    let post_clear = dhat::HeapStats::get();
    dhat::assert!(
        post_clear.curr_bytes < TILE_BYTES_RGBA8,
        "clearing and dropping cache must release all tile buffers (curr_bytes = {})",
        post_clear.curr_bytes
    );
}

#[test]
#[cfg_attr(
    miri,
    ignore = "dhat global allocator uses OS/backtrace intrinsics unsupported by Miri"
)]
fn five_hundred_page_scroll_stays_within_48_mib_heap_cap() {
    #[cfg(not(miri))]
    scroll_workload();
}
