//! Property-based invariants (`proptest`) and Miri-friendly randomized stress tests
//! for `SlidingWindowTileCache` and `TilePriorityQueue`.

#![expect(
    clippy::expect_used,
    reason = "Property and stress tests use expect with descriptive failure messages"
)]

use std::collections::{BTreeMap, HashMap, HashSet};

use kite_tile_cache::{
    DocId, PageIndex, RenderPreset, RenderRequest, SlidingWindowTileCache, TileBitmap, TileKey,
    TilePriority, TilePriorityQueue, TILE_BYTES_RGBA8, TILE_SIZE_PX,
};
use proptest::prelude::{prop, prop_assert, prop_assert_eq, proptest, ProptestConfig, Strategy};

fn make_key(
    doc_id: DocId,
    page_index: PageIndex,
    tile_x: u16,
    tile_y: u16,
    zoom_pct: u16,
) -> TileKey {
    TileKey {
        doc_id,
        page_index,
        tile_x,
        tile_y,
        zoom_pct,
        preset: RenderPreset::TypedAcademic,
    }
}

fn make_bitmap(width: u32, height: u32, fill: u8) -> TileBitmap {
    let len = usize::try_from(width)
        .expect("width fits usize")
        .checked_mul(usize::try_from(height).expect("height fits usize"))
        .and_then(|px| px.checked_mul(4))
        .expect("pixel byte length does not overflow");
    TileBitmap::new(width, height, vec![fill; len]).expect("valid test tile dimensions")
}

fn arb_priority() -> impl Strategy<Value = TilePriority> {
    prop::sample::select(vec![
        TilePriority::Visible,
        TilePriority::PrefetchNear,
        TilePriority::PrefetchOuter,
    ])
}

fn arb_preset() -> impl Strategy<Value = RenderPreset> {
    prop::sample::select(vec![
        RenderPreset::TypedAcademic,
        RenderPreset::PresentationGraphics,
        RenderPreset::ScannedNotes,
    ])
}

proptest! {
    #![proptest_config(ProptestConfig {
        failure_persistence: None,
        ..ProptestConfig::default()
    })]

    #[test]
    #[cfg_attr(
        miri,
        ignore = "proptest uses OS env/fs calls unsupported under Miri isolation"
    )]
    fn prop_fifo_eviction_retains_newest_distinct_keys_and_exact_byte_count(
        cap_tiles in 1usize..=6,
        ops in prop::collection::vec((0u32..=20, 0u16..=3, 0u8..=255), 1..60),
    ) {
        let mut cache = SlidingWindowTileCache::new(cap_tiles * TILE_BYTES_RGBA8);
        let mut expected_fifo: Vec<(TileKey, u8)> = Vec::new();
        let mut expected_evictions: u64 = 0;

        for (page, tile_x, fill) in ops {
            let key = make_key(1, page, tile_x, 0, 100);
            let bmp = make_bitmap(TILE_SIZE_PX, TILE_SIZE_PX, fill);
            let inserted = cache.insert(key, bmp);
            prop_assert!(inserted, "1 MiB tile must always insert when cap >= 1 MiB");

            if let Some(pos) = expected_fifo.iter().position(|(k, _)| *k == key) {
                expected_fifo.remove(pos);
            } else if expected_fifo.len() == cap_tiles {
                expected_fifo.remove(0);
                expected_evictions = expected_evictions.saturating_add(1);
            }
            expected_fifo.push((key, fill));

            prop_assert_eq!(cache.len(), expected_fifo.len(), "resident count matches model");
            prop_assert_eq!(
                cache.current_bytes(),
                expected_fifo.len() * TILE_BYTES_RGBA8,
                "byte count matches exact resident tile sum"
            );
            prop_assert!(
                cache.current_bytes() <= cache.max_bytes(),
                "current_bytes must never exceed max_bytes"
            );
            prop_assert_eq!(
                cache.stats().evictions,
                expected_evictions,
                "eviction count matches FIFO capacity model"
            );
        }

        for (key, expected_fill) in expected_fifo {
            let bmp = cache.peek(&key);
            prop_assert!(bmp.is_some(), "expected newest FIFO key to remain resident");
            prop_assert_eq!(
                bmp.map(|b| b.rgba()[0]),
                Some(expected_fill),
                "re-inserted key must hold updated pixel payload"
            );
        }
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "proptest uses OS env/fs calls unsupported under Miri isolation"
    )]
    fn prop_stale_zoom_replacement_drops_only_stale_scales_on_target_page(
        cap_tiles in 2usize..=8,
        ops in prop::collection::vec((1u64..=2, 0u32..=4, 0u16..=1, 0usize..4), 1..60),
    ) {
        let zooms = [75u16, 100, 150, 200];
        let mut cache = SlidingWindowTileCache::new(cap_tiles * TILE_BYTES_RGBA8);
        let mut model: HashMap<TileKey, usize> = HashMap::new();

        for (step, (doc_id, page, tile_x, zoom_idx)) in ops.into_iter().enumerate() {
            let zoom_pct = zooms[zoom_idx];
            let key = make_key(doc_id, page, tile_x, 0, zoom_pct);
            let bmp = make_bitmap(64, 64, u8::try_from(step % 251).unwrap_or(0));

            let ok = cache.insert_and_replace_stale_zoom(key, bmp);
            prop_assert!(ok, "small tile must insert into >=1 MiB cache");

            // Model: evict stale zoom on (doc_id, page)
            model.retain(|k, _| {
                !(k.doc_id == doc_id && k.page_index == page && k.zoom_pct != zoom_pct)
            });
            model.insert(key, 64 * 64 * 4);

            // Verify zero stale-zoom fallback tiles remain on (doc_id, page)
            prop_assert!(
                cache.get_stale_fallback_for_page(doc_id, page, zoom_pct).is_empty(),
                "insert_and_replace_stale_zoom must leave zero stale zoom tiles on target page"
            );
            prop_assert!(
                cache.peek(&key).is_some(),
                "newly inserted zoom tile must be resident"
            );
            prop_assert!(
                cache.current_bytes() <= cache.max_bytes(),
                "byte cap must hold during stale zoom replacement"
            );
            prop_assert_eq!(
                cache.len(),
                model.len(),
                "resident count must match stale-zoom replacement model"
            );
        }
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "proptest uses OS env/fs calls unsupported under Miri isolation"
    )]
    fn prop_window_eviction_and_tab_shedding_preserve_isolation_and_bounds(
        doc1_pages in prop::collection::vec(0u32..=20, 1..25),
        doc2_pages in prop::collection::vec((0u32..=10, 0u16..=2, 0usize..3), 1..20),
        min_vis in 0u32..=20,
        max_vis in 0u32..=20,
        radius in 0u32..=4,
        thumb_page in prop::option::of(0u32..=10),
    ) {
        let zooms = [100u16, 150, 200];
        let mut cache = SlidingWindowTileCache::new(64 * TILE_BYTES_RGBA8);
        let mut doc1_keys: HashSet<TileKey> = HashSet::new();
        let mut doc2_keys: HashSet<TileKey> = HashSet::new();

        for page in doc1_pages {
            let key = make_key(1, page, 0, 0, 100);
            prop_assert!(cache.insert(key, make_bitmap(32, 32, 1)));
            doc1_keys.insert(key);
        }
        for (page, tile_x, zoom_idx) in doc2_pages {
            let key = make_key(2, page, tile_x, 0, zooms[zoom_idx]);
            prop_assert!(cache.insert(key, make_bitmap(32, 32, 2)));
            doc2_keys.insert(key);
        }

        let (lo_in, hi_in) = if min_vis <= max_vis {
            (min_vis, max_vis)
        } else {
            (max_vis, min_vis)
        };
        let low = lo_in.saturating_sub(radius);
        let high = hi_in.saturating_add(radius);

        let before_evictions = cache.stats().evictions;
        let evicted = cache.evict_outside_window(1, min_vis, max_vis, radius);
        prop_assert_eq!(
            cache.stats().evictions,
            before_evictions + u64::try_from(evicted).unwrap_or(u64::MAX),
            "window eviction must increment evictions counter by exact evicted count"
        );

        let mut expected_doc1_kept = 0usize;
        for key in &doc1_keys {
            let in_window = key.page_index >= low && key.page_index <= high;
            prop_assert_eq!(
                cache.peek(key).is_some(),
                in_window,
                "doc1 page retention must match [low, high]"
            );
            if in_window {
                expected_doc1_kept += 1;
            }
        }
        prop_assert_eq!(
            evicted,
            doc1_keys.len() - expected_doc1_kept,
            "evicted count must equal doc1 keys outside window"
        );

        // Doc 2 must be completely untouched by doc 1 window eviction.
        for key in &doc2_keys {
            prop_assert!(
                cache.peek(key).is_some(),
                "doc2 tiles must remain untouched when evicting doc1"
            );
        }

        // Shed doc 2 keeping optional thumbnail on thumb_page.
        let expected_kept_thumb = thumb_page.and_then(|tp| {
            doc2_keys
                .iter()
                .filter(|k| k.page_index == tp && k.tile_x == 0 && k.tile_y == 0)
                .min_by_key(|k| k.zoom_pct)
                .copied()
        });
        let shed = cache.shed_inactive_doc(2, thumb_page);
        let expected_doc2_kept = usize::from(expected_kept_thumb.is_some());
        prop_assert_eq!(
            shed,
            doc2_keys.len() - expected_doc2_kept,
            "shed count must match non-thumbnail doc2 tiles"
        );

        for key in &doc2_keys {
            prop_assert_eq!(
                cache.peek(key).is_some(),
                Some(*key) == expected_kept_thumb,
                "only lowest-zoom (0,0) thumbnail on thumb_page may survive shedding"
            );
        }
        prop_assert_eq!(
            cache.len(),
            expected_doc1_kept + expected_doc2_kept,
            "total resident count matches doc1 kept + doc2 thumbnail"
        );
        prop_assert_eq!(
            cache.current_bytes(),
            (expected_doc1_kept + expected_doc2_kept) * (32 * 32 * 4),
            "current_bytes must equal exact sum of remaining tiles"
        );
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "proptest uses OS env/fs calls unsupported under Miri isolation"
    )]
    fn prop_priority_queue_deduplicates_never_downgrades_and_pops_in_priority_order(
        requests in prop::collection::vec(
            (1u64..=2, 0u32..=10, 0u16..=3, arb_priority(), arb_preset()),
            1..80,
        ),
        cancel_min in 0u32..=10,
        cancel_max in 0u32..=10,
        cancel_radius in 0u32..=2,
    ) {
        let mut queue = TilePriorityQueue::new();
        let mut model: HashMap<TileKey, (TilePriority, RenderPreset)> = HashMap::new();

        for (doc_id, page_index, tile_x, priority, preset) in requests {
            let key = make_key(doc_id, page_index, tile_x, 0, 100);
            queue.push(RenderRequest {
                key,
                priority,
                preset,
            });
            model
                .entry(key)
                .and_modify(|(existing_prio, existing_preset)| {
                    if priority < *existing_prio {
                        *existing_prio = priority;
                    }
                    *existing_preset = preset;
                })
                .or_insert((priority, preset));

            prop_assert_eq!(
                queue.len(),
                model.len(),
                "queue must deduplicate requests by TileKey"
            );
            prop_assert!(queue.contains(&key), "pushed key must be present in queue");
        }

        // Cancel outside window on doc 1 and verify doc 2 is unaffected.
        let (lo_in, hi_in) = if cancel_min <= cancel_max {
            (cancel_min, cancel_max)
        } else {
            (cancel_max, cancel_min)
        };
        let low = lo_in.saturating_sub(cancel_radius);
        let high = hi_in.saturating_add(cancel_radius);

        let before_len = model.len();
        model.retain(|k, _| !(k.doc_id == 1 && (k.page_index < low || k.page_index > high)));
        let cancelled = queue.cancel_outside_window(1, cancel_min, cancel_max, cancel_radius);
        prop_assert_eq!(
            cancelled,
            before_len - model.len(),
            "cancelled count must match doc1 keys outside window"
        );
        prop_assert_eq!(queue.len(), model.len(), "queue len must match after cancel");

        // Drain queue and assert non-decreasing TilePriority and exact (priority, preset) match.
        let mut prev_priority: Option<TilePriority> = None;
        let mut popped_by_tier: BTreeMap<TilePriority, Vec<TileKey>> = BTreeMap::new();

        while let Some(req) = queue.pop_next() {
            if let Some(prev) = prev_priority {
                prop_assert!(
                    prev <= req.priority,
                    "popped priorities must be monotonically non-decreasing"
                );
            }
            prev_priority = Some(req.priority);

            let expected = model.remove(&req.key);
            prop_assert_eq!(
                expected,
                Some((req.priority, req.preset)),
                "popped request must carry highest observed priority and latest preset"
            );
            popped_by_tier.entry(req.priority).or_default().push(req.key);
        }

        prop_assert!(queue.is_empty(), "queue must be empty after draining");
        prop_assert!(model.is_empty(), "all remaining model keys must be popped");
    }
}

/// Deterministic pure-Rust randomized stress test compatible with Miri isolation
/// (no `getrandom`, `getcwd`, or filesystem persistence).
#[test]
fn miri_randomized_cache_and_queue_invariants() {
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    let mut cache = SlidingWindowTileCache::new(4 * TILE_BYTES_RGBA8);
    let mut queue = TilePriorityQueue::new();
    let priorities = [
        TilePriority::Visible,
        TilePriority::PrefetchNear,
        TilePriority::PrefetchOuter,
    ];
    let presets = [
        RenderPreset::TypedAcademic,
        RenderPreset::PresentationGraphics,
        RenderPreset::ScannedNotes,
    ];
    let zooms = [75u16, 100, 150, 200];

    for step in 0..120u32 {
        let doc_id = (next_u64() % 2) + 1;
        let page = u32::try_from(next_u64() % 12).expect("mod 12 fits u32");
        let tile_x = u16::try_from(next_u64() % 3).expect("mod 3 fits u16");
        let zoom_pct = zooms[usize::try_from(next_u64() % 4).expect("mod 4 fits usize")];
        let key = make_key(doc_id, page, tile_x, 0, zoom_pct);

        let prio = priorities[usize::try_from(next_u64() % 3).expect("mod 3 fits usize")];
        let preset = presets[usize::try_from(next_u64() % 3).expect("mod 3 fits usize")];
        queue.push(RenderRequest {
            key,
            priority: prio,
            preset,
        });

        let fill = u8::try_from(step % 251).expect("mod 251 fits u8");
        if step % 3 == 0 {
            assert!(
                cache.insert_and_replace_stale_zoom(key, make_bitmap(256, 256, fill)),
                "256x256 tile must fit in 4 MiB cache"
            );
            assert!(
                cache
                    .get_stale_fallback_for_page(doc_id, page, zoom_pct)
                    .is_empty(),
                "stale zoom tiles must be evicted on atomic replacement"
            );
        } else {
            assert!(
                cache.insert(key, make_bitmap(TILE_SIZE_PX, TILE_SIZE_PX, fill)),
                "1 MiB tile must fit in 4 MiB cache"
            );
        }

        assert!(
            cache.current_bytes() <= cache.max_bytes(),
            "cache bytes must stay bounded"
        );

        if step % 15 == 0 {
            let _ = cache.evict_outside_window(1, page, page, 2);
            let _ = queue.cancel_outside_window(1, page, page, 2);
        }
        if step % 40 == 0 {
            let _ = cache.shed_inactive_doc(2, Some(page));
            let _ = queue.cancel_doc(2);
        }
    }

    let mut last_prio = None;
    while let Some(req) = queue.pop_next() {
        if let Some(prev) = last_prio {
            assert!(prev <= req.priority, "queue priority order must hold");
        }
        last_prio = Some(req.priority);
    }
    cache.clear();
    assert_eq!(cache.current_bytes(), 0, "clear must reset cache bytes");
}
