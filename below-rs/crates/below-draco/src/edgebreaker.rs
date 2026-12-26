//! `MESH_EDGEBREAKER_ENCODING` (method = 1) encoder & decoder.
//!
//! Bit-compatible with Google's official `draco3dgltf@1.5.7`:
//! - Encoder: `MESH_EDGEBREAKER_STANDARD_ENCODING` (0) + `MESH_TRAVERSAL_DEPTH_FIRST` (0)
//!   + `PREDICTION_PARALLELOGRAM` (1) + `PREDICTION_TRANSFORM_WRAP` (1) + `ATTRIBUTE_QUANTIZATION_TRANSFORM`
//!   + rANS symbol coding.
//! - Decoder: supports both `STANDARD` (0) and `VALENCE` (2) CLERS coding, topology split events,
//!   holes, multiple connected components, attribute seam decoders (`num_attribute_data > 0`),
//!   `DEPTH_FIRST` (0) & `PREDICTION_DEGREE` (1) traversals, and `NONE` / `DIFFERENCE` /
//!   `PARALLELOGRAM` / `CONSTRAINED_MULTI_PARALLELOGRAM` / `TEX_COORDS_PORTABLE` / `GEOMETRIC_NORMAL`.

use crate::buffer::{signed_to_symbol, symbol_to_signed, DecoderBuffer, EncoderBuffer};
use crate::corner_table::{face_of, next, prev, CornerTable, INVALID};
use crate::prediction::{
    decode_difference_prediction, PredictionTransform, PREDICTION_CONSTRAINED_MULTI_PARALLELOGRAM,
    PREDICTION_DIFFERENCE, PREDICTION_GEOMETRIC_NORMAL, PREDICTION_NONE, PREDICTION_PARALLELOGRAM,
    PREDICTION_TEX_COORDS_PORTABLE,
};
use crate::rans::{
    decode_symbols, encode_symbols, RAnsBitDecoder, RAnsBitEncoder, RAnsSymbolDecoder,
};
use crate::sequential::{
    decode_and_apply_portable_transform, decode_integer_values,
    encode_sequential_attribute_transform, prepare_attribute, read_seq_attr_headers,
    PortableAttrData, PreparedAttr, SeqAttrHeader, SEQ_ATTR_GENERIC, SEQ_ATTR_INTEGER,
    SEQ_ATTR_NORMALS, SEQ_ATTR_QUANTIZATION,
};
use crate::{AttributeData, DracoError, DracoMesh, EncodeOptions};

pub const EB_STANDARD_ENCODING: u8 = 0;
pub const EB_VALENCE_ENCODING: u8 = 2;

pub const MESH_VERTEX_ATTRIBUTE: u8 = 0;
pub const MESH_CORNER_ATTRIBUTE: u8 = 1;

pub const TRAVERSAL_DEPTH_FIRST: u8 = 0;
pub const TRAVERSAL_PREDICTION_DEGREE: u8 = 1;

// CLERS symbol bit patterns (Draco `EdgebreakerTopologyBitPattern`)
pub const TOPOLOGY_C: u8 = 0x0; // 1 bit: 0
pub const TOPOLOGY_S: u8 = 0x1; // 3 bits: 001
pub const TOPOLOGY_L: u8 = 0x3; // 3 bits: 011
pub const TOPOLOGY_R: u8 = 0x5; // 3 bits: 101
pub const TOPOLOGY_E: u8 = 0x7; // 3 bits: 111

const LEFT_FACE_EDGE: u8 = 0;
const RIGHT_FACE_EDGE: u8 = 1;

#[derive(Debug, Clone, Copy)]
struct TopologySplitEvent {
    source_symbol_id: u32,
    split_symbol_id: u32,
    source_edge: u8,
}

// ============================================================================
// Edgebreaker Encoder
// ============================================================================

pub fn encode_edgebreaker(
    mesh: &DracoMesh,
    options: &EncodeOptions,
    out: &mut EncoderBuffer,
) -> Result<(), DracoError> {
    if mesh.indices.is_empty() {
        return Err(DracoError::InvalidInput("cannot edgebreaker-encode empty mesh"));
    }

    // 1. Build manifold corner table (splits pinch vertices & compacts unreferenced vertices)
    let (ct, ct_to_orig) = CornerTable::from_indices(mesh.num_points, &mesh.indices);
    if ct.num_faces == 0 || ct.num_vertices == 0 {
        return Err(DracoError::InvalidInput("empty corner table"));
    }

    // 2. Run forward Edgebreaker CLERS traversal
    let eb = run_edgebreaker_encode_traversal(&ct);

    // 3. Write Edgebreaker connectivity header & streams
    out.write_u8(EB_STANDARD_ENCODING);
    out.write_varint_u32(ct.num_vertices as u32); // num_encoded_vertices
    out.write_varint_u32(ct.num_faces as u32); // num_faces
    out.write_u8(0); // num_attribute_data = 0 (all attrs share vertex topology!)
    out.write_varint_u32(eb.symbols.len() as u32); // num_encoded_symbols
    out.write_varint_u32(eb.num_split_symbols); // num_encoded_split_symbols

    // 4. Write topology split events
    out.write_varint_u32(eb.split_events.len() as u32);
    if !eb.split_events.is_empty() {
        let mut last_id = 0u32;
        for ev in &eb.split_events {
            out.write_varint_u32(ev.source_symbol_id - last_id);
            out.write_varint_u32(ev.source_symbol_id - ev.split_symbol_id);
            last_id = ev.source_symbol_id;
        }
        out.start_bit_encoding();
        for ev in &eb.split_events {
            out.write_bits(u32::from(ev.source_edge), 1);
        }
        out.end_bit_encoding();
    }

    // 5. Write CLERS symbols in REVERSE order (decoder reads from last symbol back to first!)
    let mut sym_buf = EncoderBuffer::with_capacity(eb.symbols.len() / 2 + 16);
    sym_buf.start_bit_encoding();
    for &sym in eb.symbols.iter().rev() {
        if sym == TOPOLOGY_C {
            sym_buf.write_bits(0, 1);
        } else {
            sym_buf.write_bits(u32::from(sym), 3);
        }
    }
    sym_buf.end_bit_encoding();
    out.write_varint_u32(sym_buf.len() as u32);
    out.write_bytes(&sym_buf.data);

    // 6. Write start_face_config bits via RAnsBitEncoder
    //    (Decoder pops components from active_corner_stack in forward order: comp 0, comp 1, ...)
    let mut start_face_enc = RAnsBitEncoder::with_capacity(eb.start_face_configs.len());
    for &is_interior in &eb.start_face_configs {
        start_face_enc.encode_bit(is_interior);
    }
    start_face_enc.end_encoding(out);

    // 7. Compute Depth-First traversal order of vertices matching the decoder's exact
    //    `for f in 0..num_faces { traverse_from(3*f) }` order!
    //    In the decoder, face `0` is the LAST encoded symbol's corner (`eb.sym_corners.last()`),
    //    followed by remaining symbols in reverse, followed by interior start faces!
    let mut dec_order_corners = Vec::with_capacity(ct.num_faces);
    for &c in eb.sym_corners.iter().rev() {
        dec_order_corners.push(c);
    }
    for &c in &eb.interior_start_corners {
        dec_order_corners.push(c);
    }
    let trav = depth_first_traverse(&ct, &dec_order_corners);

    // 8. Reorder mesh attributes into traversal order (handling any split pinch vertices via ct_to_orig)
    let num_enc_verts = trav.encoding_order.len();
    debug_assert_eq!(num_enc_verts, ct.num_vertices);

    // Prepare attributes in traversal order
    let mut prepared_attrs = Vec::with_capacity(mesh.attributes.len());
    for attr in &mesh.attributes {
        let reordered = reorder_attribute_for_traversal(attr, &trav.encoding_order, &ct_to_orig);
        prepared_attrs.push(prepare_attribute(&reordered, options)?);
    }

    // 9. Write AttributesDecoderData (1 primary MESH_VERTEX_ATTRIBUTE decoder for all attributes)
    out.write_u8(1); // num_attributes_decoders = 1
    out.write_i8(-1); // att_data_id = -1 (primary mesh connectivity)
    out.write_u8(MESH_VERTEX_ATTRIBUTE); // decoder_type = 0
    out.write_u8(TRAVERSAL_DEPTH_FIRST); // traversal_method = 0

    // Write attribute headers for decoder 0
    out.write_varint_u32(mesh.attributes.len() as u32);
    for attr in &mesh.attributes {
        out.write_u8(attr.attribute_type as u8);
        out.write_u8(attr.data.data_type() as u8);
        out.write_u8(attr.num_components);
        out.write_u8(u8::from(attr.normalized));
        out.write_varint_u32(attr.unique_id);
    }
    for p in &prepared_attrs {
        out.write_u8(p.decoder_type());
    }

    // 10. Encode portable attributes using PREDICTION_PARALLELOGRAM + WRAP!
    for p in &prepared_attrs {
        encode_eb_attribute_portable(p, &ct, &trav, out);
    }

    // 11. Encode portable transform data
    for p in &prepared_attrs {
        encode_sequential_attribute_transform(p, out);
    }

    Ok(())
}

struct EbEncodeResult {
    symbols: Vec<u8>,
    sym_corners: Vec<u32>,
    num_split_symbols: u32,
    split_events: Vec<TopologySplitEvent>,
    start_face_configs: Vec<bool>, // true = interior, false = boundary
    interior_start_corners: Vec<u32>,
}

fn run_edgebreaker_encode_traversal(ct: &CornerTable) -> EbEncodeResult {
    let num_faces = ct.num_faces;
    let num_vertices = ct.num_vertices;

    let mut visited_faces = vec![false; num_faces];
    // Mark all boundary vertices as visited up front (exact Draco invariant: boundary vertices
    // can never be closed by `C` because their fan is open).
    let mut visited_vertices = ct.is_vertex_boundary.clone();

    let mut symbols = Vec::with_capacity(num_faces);
    let mut sym_corners = Vec::with_capacity(num_faces);
    let mut num_split_symbols = 0u32;
    let mut split_events: Vec<TopologySplitEvent> = Vec::new();
    let mut start_face_configs: Vec<bool> = Vec::new();
    let mut interior_start_corners: Vec<u32> = Vec::new();

    // Maps corner -> Some(split_symbol_id) for corners waiting on stack from `S`.
    // Indexed by CORNER (not face!) so if two different `S` splits touch two edges of the
    // same unvisited face, neither split event is ever overwritten!
    let mut pending_split_corner: Vec<Option<u32>> = vec![None; num_faces * 3];
    let mut active_stack: Vec<u32> = Vec::with_capacity(64);

    // Helper: prefer starting each connected component on a boundary corner if one exists,
    // otherwise start on an interior corner. We do two passes (boundary faces first, then interior)
    // OR check per face. Checking boundary faces first ensures any component with a boundary
    // starts cleanly on a boundary edge!
    for pass in 0..2 {
        for f in 0..num_faces {
            if visited_faces[f] {
                continue;
            }
            let base = (f * 3) as u32;
            let boundary_c = if ct.opposite(base) == INVALID {
                Some(base)
            } else if ct.opposite(base + 1) == INVALID {
                Some(base + 1)
            } else if ct.opposite(base + 2) == INVALID {
                Some(base + 2)
            } else {
                None
            };

            if pass == 0 && boundary_c.is_none() {
                continue;
            }

            let start_c = if let Some(bc) = boundary_c {
                // BOUNDARY start face: face itself will be visited & emitted in the loop below.
                start_face_configs.push(false);
                bc
            } else {
                // INTERIOR start face: mark start face & its 3 vertices visited, step across opposite(base)!
                visited_faces[f] = true;
                visited_vertices[ct.vertex(base) as usize] = true;
                visited_vertices[ct.vertex(base + 1) as usize] = true;
                visited_vertices[ct.vertex(base + 2) as usize] = true;
                start_face_configs.push(true);
                interior_start_corners.push(base);
                let opp = ct.opposite(base);
                if opp == INVALID || visited_faces[face_of(opp)] {
                    continue;
                }
                opp
            };

            active_stack.clear();
            active_stack.push(start_c);

            while let Some(mut corner) = active_stack.pop() {
                loop {
                    let cf = face_of(corner);
                    if visited_faces[cf] {
                        break;
                    }
                    visited_faces[cf] = true;
                    let sym_id = symbols.len() as u32;

                    // Check if any OTHER corner of this face was previously pushed as the LEFT branch
                    // of an `S` split!
                    // With Right(c) = opp(next(c)) and Left(c) = opp(prev(c)):
                    // - `pending_split_corner[corner]` is a normal stack pop (NOT a topology split).
                    // - `pending_split_corner[next(corner)]` means `next(corner)` was pushed -> RIGHT_FACE_EDGE!
                    // - `pending_split_corner[prev(corner)]` means `prev(corner)` was pushed -> LEFT_FACE_EDGE!
                    pending_split_corner[corner as usize] = None;
                    if let Some(split_sym_id) = pending_split_corner[next(corner) as usize].take() {
                        split_events.push(TopologySplitEvent {
                            source_symbol_id: sym_id,
                            split_symbol_id: split_sym_id,
                            source_edge: RIGHT_FACE_EDGE,
                        });
                    }
                    if let Some(split_sym_id) = pending_split_corner[prev(corner) as usize].take() {
                        split_events.push(TopologySplitEvent {
                            source_symbol_id: sym_id,
                            split_symbol_id: split_sym_id,
                            source_edge: LEFT_FACE_EDGE,
                        });
                    }

                    let tip_v = ct.vertex(corner) as usize;
                    if tip_v < num_vertices && !visited_vertices[tip_v] {
                        // Interior unvisited tip vertex -> TOPOLOGY_C!
                        visited_vertices[tip_v] = true;
                        symbols.push(TOPOLOGY_C);
                        sym_corners.push(corner);
                        corner = ct.right(corner);
                        if corner == INVALID {
                            break;
                        }
                        continue;
                    }

                    // Tip vertex already visited (or on boundary): inspect Left & Right neighbors
                    let left_c = ct.left(corner);
                    let right_c = ct.right(corner);
                    let left_unvisited = left_c != INVALID && !visited_faces[face_of(left_c)];
                    let right_unvisited = right_c != INVALID && !visited_faces[face_of(right_c)];

                    match (left_unvisited, right_unvisited) {
                        (true, true) => {
                            // TOPOLOGY_S: push Left onto stack, continue into Right!
                            symbols.push(TOPOLOGY_S);
                            sym_corners.push(corner);
                            num_split_symbols += 1;
                            pending_split_corner[left_c as usize] = Some(sym_id);
                            active_stack.push(left_c);
                            corner = right_c;
                        }
                        (true, false) => {
                            // TOPOLOGY_R: right is visited/boundary, continue into Left!
                            symbols.push(TOPOLOGY_R);
                            sym_corners.push(corner);
                            corner = left_c;
                        }
                        (false, true) => {
                            // TOPOLOGY_L: left is visited/boundary, continue into Right!
                            symbols.push(TOPOLOGY_L);
                            sym_corners.push(corner);
                            corner = right_c;
                        }
                        (false, false) => {
                            // TOPOLOGY_E: dead end, pop next branch from active_stack!
                            symbols.push(TOPOLOGY_E);
                            sym_corners.push(corner);
                            break;
                        }
                    }
                }
            }
        }
    }

    EbEncodeResult {
        symbols,
        sym_corners,
        num_split_symbols,
        split_events,
        start_face_configs,
        interior_start_corners,
    }
}

// ============================================================================
// Depth-First & Prediction-Degree Traversals (Shared by Encoder & Decoder!)
// ============================================================================

struct TraversalOrder {
    /// `encoding_order[data_id]` = corner-table vertex ID visited at step `data_id`.
    encoding_order: Vec<u32>,
    /// `vertex_to_data_id[v]` = `data_id` (`INVALID` if unvisited).
    vertex_to_data_id: Vec<u32>,
    /// `data_id_to_corner[data_id]` = the corner where vertex `encoding_order[data_id]` was first discovered.
    data_id_to_corner: Vec<u32>,
}

/// Exact Draco `DepthFirstTraverser` (`MESH_TRAVERSAL_DEPTH_FIRST = 0`).
///
/// Matches Draco `depth_first_traverser.h`:
/// Starting from each corner in `init_corners` (plus any remaining unvisited faces as fallback):
/// - Visit `vertex(c)`, `vertex(next(c))`, `vertex(prev(c))` on the initial face.
/// - Push `c` on stack; at top `cur`: try `Right(cur)` first, then `Left(cur)`, visiting
///   tip `vertex(child)` on entry!
fn depth_first_traverse(ct: &CornerTable, init_corners: &[u32]) -> TraversalOrder {
    let n_verts = ct.num_vertices;
    let n_faces = ct.num_faces;
    let mut visited_faces = vec![false; n_faces];
    let mut vertex_to_data_id = vec![INVALID; n_verts];
    let mut encoding_order = Vec::with_capacity(n_verts);
    let mut data_id_to_corner = Vec::with_capacity(n_verts);
    let mut stack: Vec<u32> = Vec::with_capacity(64);

    let visit_vertex = |c: u32,
                            v_to_d: &mut [u32],
                            enc_ord: &mut Vec<u32>,
                            d_to_c: &mut Vec<u32>| {
        let v = ct.vertex(c);
        if v != INVALID && v_to_d[v as usize] == INVALID {
            let did = enc_ord.len() as u32;
            v_to_d[v as usize] = did;
            enc_ord.push(v);
            d_to_c.push(c);
        }
    };

    let traverse_component = |start_c: u32,
                              visited_faces: &mut [bool],
                              vertex_to_data_id: &mut [u32],
                              encoding_order: &mut Vec<u32>,
                              data_id_to_corner: &mut Vec<u32>,
                              stack: &mut Vec<u32>| {
        let sf = face_of(start_c);
        if visited_faces[sf] {
            return;
        }
        visited_faces[sf] = true;
        // Exact Draco DepthFirstTraverser start-face order: next, prev, tip!
        visit_vertex(
            next(start_c),
            vertex_to_data_id,
            encoding_order,
            data_id_to_corner,
        );
        visit_vertex(
            prev(start_c),
            vertex_to_data_id,
            encoding_order,
            data_id_to_corner,
        );
        visit_vertex(start_c, vertex_to_data_id, encoding_order, data_id_to_corner);
        stack.clear();
        stack.push(start_c);

        while let Some(&cur) = stack.last() {
            // Exact Draco DepthFirstTraverser order (Right = opp(next) first, then Left = opp(prev))!
            let right_c = ct.right(cur);
            if right_c != INVALID && !visited_faces[face_of(right_c)] {
                visited_faces[face_of(right_c)] = true;
                visit_vertex(right_c, vertex_to_data_id, encoding_order, data_id_to_corner);
                stack.push(right_c);
                continue;
            }
            let left_c = ct.left(cur);
            if left_c != INVALID && !visited_faces[face_of(left_c)] {
                visited_faces[face_of(left_c)] = true;
                visit_vertex(left_c, vertex_to_data_id, encoding_order, data_id_to_corner);
                stack.push(left_c);
                continue;
            }
            stack.pop();
        }
    };

    for &ic in init_corners {
        if ic != INVALID {
            traverse_component(
                ic,
                &mut visited_faces,
                &mut vertex_to_data_id,
                &mut encoding_order,
                &mut data_id_to_corner,
                &mut stack,
            );
        }
    }
    // Safety fallback for any unvisited face
    for f in 0..n_faces {
        if !visited_faces[f] {
            traverse_component(
                (f * 3) as u32,
                &mut visited_faces,
                &mut vertex_to_data_id,
                &mut encoding_order,
                &mut data_id_to_corner,
                &mut stack,
            );
        }
    }

    TraversalOrder {
        encoding_order,
        vertex_to_data_id,
        data_id_to_corner,
    }
}

/// Draco `MeshPredictionDegreeTraverser` (`MESH_TRAVERSAL_PREDICTION_DEGREE = 1`,
/// used when `draco3dgltf` encodes at low speed settings like `speed = 0`).
fn prediction_degree_traverse(ct: &CornerTable, init_corners: &[u32]) -> TraversalOrder {
    const MAX_PRIORITY: usize = 3;
    let n_verts = ct.num_vertices;
    let n_faces = ct.num_faces;
    let mut visited_faces = vec![false; n_faces];
    let mut vertex_to_data_id = vec![INVALID; n_verts];
    let mut prediction_degree = vec![0i32; n_verts];
    let mut encoding_order = Vec::with_capacity(n_verts);
    let mut data_id_to_corner = Vec::with_capacity(n_verts);
    let mut queues: [Vec<u32>; MAX_PRIORITY] = [Vec::new(), Vec::new(), Vec::new()];

    let visit_vertex = |c: u32,
                            v_to_d: &mut [u32],
                            enc_ord: &mut Vec<u32>,
                            d_to_c: &mut Vec<u32>| {
        let v = ct.vertex(c);
        if v != INVALID && v_to_d[v as usize] == INVALID {
            let did = enc_ord.len() as u32;
            v_to_d[v as usize] = did;
            enc_ord.push(v);
            d_to_c.push(c);
        }
    };

    let compute_priority = |c: u32, pred_deg: &mut [i32], v_to_d: &[u32]| -> usize {
        let v = ct.vertex(c) as usize;
        if v_to_d[v] != INVALID {
            // Already-visited tip vertex gets highest priority (0) so known faces expand first!
            return 0;
        }
        pred_deg[v] += 1;
        let deg = pred_deg[v];
        if deg >= 2 {
            1
        } else {
            2
        }
    };

    let mut traverse_from = |start_c: u32| {
        let sf = face_of(start_c);
        if visited_faces[sf] {
            return;
        }
        visited_faces[sf] = true;
        visit_vertex(
            next(start_c),
            &mut vertex_to_data_id,
            &mut encoding_order,
            &mut data_id_to_corner,
        );
        visit_vertex(
            prev(start_c),
            &mut vertex_to_data_id,
            &mut encoding_order,
            &mut data_id_to_corner,
        );
        visit_vertex(
            start_c,
            &mut vertex_to_data_id,
            &mut encoding_order,
            &mut data_id_to_corner,
        );

        let mut best_prio = 0usize;
        queues[0].push(start_c);
        let mut first = true;

        loop {
            while best_prio < MAX_PRIORITY && queues[best_prio].is_empty() {
                best_prio += 1;
            }
            if best_prio >= MAX_PRIORITY {
                break;
            }
            let cur = queues[best_prio].pop().unwrap();
            let cf = face_of(cur);
            if first {
                first = false;
            } else if visited_faces[cf] {
                continue;
            } else {
                visited_faces[cf] = true;
                visit_vertex(
                    cur,
                    &mut vertex_to_data_id,
                    &mut encoding_order,
                    &mut data_id_to_corner,
                );
            }
            // Add unvisited right and left neighbors to priority queues
            for &child in &[ct.right(cur), ct.left(cur)] {
                if child != INVALID && !visited_faces[face_of(child)] {
                    let p = compute_priority(child, &mut prediction_degree, &vertex_to_data_id);
                    if p < best_prio {
                        best_prio = p;
                    }
                    queues[p].push(child);
                }
            }
        }
    };

    for &ic in init_corners {
        if ic != INVALID {
            traverse_from(ic);
        }
    }
    for f in 0..n_faces {
        traverse_from((f * 3) as u32);
    }

    TraversalOrder {
        encoding_order,
        vertex_to_data_id,
        data_id_to_corner,
    }
}

// ============================================================================
// Parallelogram Prediction (Encoder & Decoder)
// ============================================================================

/// Compute parallelogram prediction entry IDs `(v_opp, v_next, v_prev)` for corner `c`,
/// returning `Some((d_opp, d_next, d_prev))` if all 3 opposite-triangle vertices have
/// `data_id < current_data_id`.
#[inline]
fn parallelogram_entries(
    ct: &CornerTable,
    vertex_to_data_id: &[u32],
    c: u32,
    current_data_id: u32,
) -> Option<(usize, usize, usize)> {
    let opp = ct.opposite(c);
    if opp == INVALID {
        return None;
    }
    let v_opp = ct.vertex(opp);
    let v_next = ct.vertex(next(opp));
    let v_prev = ct.vertex(prev(opp));
    if v_opp == INVALID || v_next == INVALID || v_prev == INVALID {
        return None;
    }
    let d_opp = vertex_to_data_id[v_opp as usize];
    let d_next = vertex_to_data_id[v_next as usize];
    let d_prev = vertex_to_data_id[v_prev as usize];
    if d_opp < current_data_id && d_next < current_data_id && d_prev < current_data_id {
        Some((d_opp as usize, d_next as usize, d_prev as usize))
    } else {
        None
    }
}

fn encode_parallelogram_prediction(
    values: &[i32],
    num_components: usize,
    ct: &CornerTable,
    trav: &TraversalOrder,
    transform: &PredictionTransform,
) -> Vec<i32> {
    let n = trav.encoding_order.len();
    let mut corr = vec![0i32; values.len()];
    if n == 0 || num_components == 0 {
        return corr;
    }
    // data_id 0 predicted from 0
    for comp in 0..num_components {
        corr[comp] = transform.compute_correction(values[comp], 0);
    }
    for did in 1..n {
        let c = trav.data_id_to_corner[did];
        let base = did * num_components;
        if let Some((d_opp, d_next, d_prev)) =
            parallelogram_entries(ct, &trav.vertex_to_data_id, c, did as u32)
        {
            let b_opp = d_opp * num_components;
            let b_next = d_next * num_components;
            let b_prev = d_prev * num_components;
            for comp in 0..num_components {
                let pred = (i64::from(values[b_next + comp]) + i64::from(values[b_prev + comp])
                    - i64::from(values[b_opp + comp])) as i32;
                corr[base + comp] = transform.compute_correction(values[base + comp], pred);
            }
        } else {
            let b_prev = (did - 1) * num_components;
            for comp in 0..num_components {
                corr[base + comp] =
                    transform.compute_correction(values[base + comp], values[b_prev + comp]);
            }
        }
    }
    corr
}

fn decode_parallelogram_prediction(
    values: &mut [i32],
    num_components: usize,
    ct: &CornerTable,
    trav: &TraversalOrder,
    transform: &PredictionTransform,
) {
    let n = trav.encoding_order.len();
    if n == 0 || num_components == 0 {
        return;
    }
    for comp in 0..num_components {
        values[comp] = transform.compute_original(0, values[comp]);
    }
    for did in 1..n {
        let c = trav.data_id_to_corner[did];
        let base = did * num_components;
        if let Some((d_opp, d_next, d_prev)) =
            parallelogram_entries(ct, &trav.vertex_to_data_id, c, did as u32)
        {
            let b_opp = d_opp * num_components;
            let b_next = d_next * num_components;
            let b_prev = d_prev * num_components;
            for comp in 0..num_components {
                let pred = (i64::from(values[b_next + comp]) + i64::from(values[b_prev + comp])
                    - i64::from(values[b_opp + comp])) as i32;
                values[base + comp] = transform.compute_original(pred, values[base + comp]);
            }
        } else {
            let b_prev = (did - 1) * num_components;
            for comp in 0..num_components {
                values[base + comp] =
                    transform.compute_original(values[b_prev + comp], values[base + comp]);
            }
        }
    }
}

/// Decode `PREDICTION_CONSTRAINED_MULTI_PARALLELOGRAM` (scheme = 4).
/// Reads scheme data (4 contexts of `[num_flags: varint][RAnsBitDecoder]`) BEFORE `WRAP` transform data!
fn decode_constrained_multi_parallelogram(
    values: &mut [i32],
    num_components: usize,
    ct: &CornerTable,
    trav: &TraversalOrder,
    transform_type: i8,
    input: &mut DecoderBuffer<'_>,
) -> Result<(), DracoError> {
    const MAX_NUM_PARALLELOGRAMS: usize = 4;
    let mut is_crease_flags: Vec<Vec<bool>> = Vec::with_capacity(MAX_NUM_PARALLELOGRAMS);
    for _ in 0..MAX_NUM_PARALLELOGRAMS {
        let num_flags = input.read_varint_u32()? as usize;
        let mut flags = Vec::with_capacity(num_flags);
        if num_flags > 0 {
            let mut dec = RAnsBitDecoder::start_decoding(input)?;
            for _ in 0..num_flags {
                flags.push(dec.decode_next_bit()?);
            }
        }
        is_crease_flags.push(flags);
    }
    let transform = PredictionTransform::read_transform_data(transform_type, input)?;
    let mut flag_cursors = [0usize; MAX_NUM_PARALLELOGRAMS];

    let n = trav.encoding_order.len();
    if n == 0 || num_components == 0 {
        return Ok(());
    }
    for comp in 0..num_components {
        values[comp] = transform.compute_original(0, values[comp]);
    }

    let mut pred_vals = vec![0i64; num_components];
    let mut valid_parallelograms: [(usize, usize, usize); MAX_NUM_PARALLELOGRAMS] =
        [(0, 0, 0); MAX_NUM_PARALLELOGRAMS];

    for did in 1..n {
        let start_c = trav.data_id_to_corner[did];
        // Collect up to 4 valid parallelograms swinging LEFT around vertex(start_c) (Draco order!)
        let mut count = 0usize;
        let mut c = start_c;
        while c != INVALID && count < MAX_NUM_PARALLELOGRAMS {
            if let Some(tri) = parallelogram_entries(ct, &trav.vertex_to_data_id, c, did as u32) {
                valid_parallelograms[count] = tri;
                count += 1;
            }
            c = ct.swing_left(c);
            if c == start_c {
                break;
            }
        }
        if c == INVALID && count < MAX_NUM_PARALLELOGRAMS {
            let mut cr = ct.swing_right(start_c);
            while cr != INVALID && count < MAX_NUM_PARALLELOGRAMS {
                if let Some(tri) =
                    parallelogram_entries(ct, &trav.vertex_to_data_id, cr, did as u32)
                {
                    valid_parallelograms[count] = tri;
                    count += 1;
                }
                cr = ct.swing_right(cr);
            }
        }

        let base = did * num_components;
        let mut num_used = 0i64;
        for p in &mut pred_vals {
            *p = 0;
        }
        if count > 0 {
            let flags = &is_crease_flags[count - 1];
            let cursor = &mut flag_cursors[count - 1];
            for k in 0..count {
                let is_crease = if *cursor < flags.len() {
                    let b = flags[*cursor];
                    *cursor += 1;
                    b
                } else {
                    false
                };
                if !is_crease {
                    let (d_opp, d_next, d_prev) = valid_parallelograms[k];
                    let b_opp = d_opp * num_components;
                    let b_next = d_next * num_components;
                    let b_prev = d_prev * num_components;
                    for comp in 0..num_components {
                        pred_vals[comp] += i64::from(values[b_next + comp])
                            + i64::from(values[b_prev + comp])
                            - i64::from(values[b_opp + comp]);
                    }
                    num_used += 1;
                }
            }
        }

        if num_used > 0 {
            for comp in 0..num_components {
                let pred = (pred_vals[comp] / num_used) as i32;
                values[base + comp] = transform.compute_original(pred, values[base + comp]);
            }
        } else {
            let b_prev = (did - 1) * num_components;
            for comp in 0..num_components {
                values[base + comp] =
                    transform.compute_original(values[b_prev + comp], values[base + comp]);
            }
        }
    }
    Ok(())
}

/// Reorder an attribute's vertex data into Edgebreaker traversal order.
fn reorder_attribute_for_traversal(
    attr: &crate::DracoAttribute,
    encoding_order: &[u32],
    ct_to_orig: &[u32],
) -> crate::DracoAttribute {
    let nc = usize::from(attr.num_components);
    let n = encoding_order.len();
    let data = match &attr.data {
        AttributeData::F32(src) => {
            let mut dst = vec![0.0f32; n * nc];
            for (did, &ct_v) in encoding_order.iter().enumerate() {
                let orig = ct_to_orig[ct_v as usize] as usize;
                dst[did * nc..(did + 1) * nc]
                    .copy_from_slice(&src[orig * nc..(orig + 1) * nc]);
            }
            AttributeData::F32(dst)
        }
        AttributeData::U8(src) => {
            let mut dst = vec![0u8; n * nc];
            for (did, &ct_v) in encoding_order.iter().enumerate() {
                let orig = ct_to_orig[ct_v as usize] as usize;
                dst[did * nc..(did + 1) * nc]
                    .copy_from_slice(&src[orig * nc..(orig + 1) * nc]);
            }
            AttributeData::U8(dst)
        }
        AttributeData::I8(src) => {
            let mut dst = vec![0i8; n * nc];
            for (did, &ct_v) in encoding_order.iter().enumerate() {
                let orig = ct_to_orig[ct_v as usize] as usize;
                dst[did * nc..(did + 1) * nc]
                    .copy_from_slice(&src[orig * nc..(orig + 1) * nc]);
            }
            AttributeData::I8(dst)
        }
        AttributeData::U16(src) => {
            let mut dst = vec![0u16; n * nc];
            for (did, &ct_v) in encoding_order.iter().enumerate() {
                let orig = ct_to_orig[ct_v as usize] as usize;
                dst[did * nc..(did + 1) * nc]
                    .copy_from_slice(&src[orig * nc..(orig + 1) * nc]);
            }
            AttributeData::U16(dst)
        }
        AttributeData::I16(src) => {
            let mut dst = vec![0i16; n * nc];
            for (did, &ct_v) in encoding_order.iter().enumerate() {
                let orig = ct_to_orig[ct_v as usize] as usize;
                dst[did * nc..(did + 1) * nc]
                    .copy_from_slice(&src[orig * nc..(orig + 1) * nc]);
            }
            AttributeData::I16(dst)
        }
        AttributeData::U32(src) => {
            let mut dst = vec![0u32; n * nc];
            for (did, &ct_v) in encoding_order.iter().enumerate() {
                let orig = ct_to_orig[ct_v as usize] as usize;
                dst[did * nc..(did + 1) * nc]
                    .copy_from_slice(&src[orig * nc..(orig + 1) * nc]);
            }
            AttributeData::U32(dst)
        }
        AttributeData::I32(src) => {
            let mut dst = vec![0i32; n * nc];
            for (did, &ct_v) in encoding_order.iter().enumerate() {
                let orig = ct_to_orig[ct_v as usize] as usize;
                dst[did * nc..(did + 1) * nc]
                    .copy_from_slice(&src[orig * nc..(orig + 1) * nc]);
            }
            AttributeData::I32(dst)
        }
    };
    crate::DracoAttribute {
        attribute_type: attr.attribute_type,
        num_components: attr.num_components,
        normalized: attr.normalized,
        unique_id: attr.unique_id,
        data,
    }
}

fn encode_eb_attribute_portable(
    prepared: &PreparedAttr,
    ct: &CornerTable,
    trav: &TraversalOrder,
    out: &mut EncoderBuffer,
) {
    match prepared {
        PreparedAttr::Generic { raw } => {
            out.write_bytes(raw);
        }
        PreparedAttr::Quantized {
            values,
            num_components,
            ..
        }
        | PreparedAttr::Integer {
            values,
            num_components,
        } => {
            if values.is_empty() {
                out.write_i8(PREDICTION_NONE);
                out.write_u8(1);
                return;
            }
            let transform = PredictionTransform::wrap_for_values(values);
            let corrections =
                encode_parallelogram_prediction(values, *num_components, ct, trav, &transform);

            out.write_i8(PREDICTION_PARALLELOGRAM);
            out.write_i8(transform.transform_type());
            out.write_u8(1); // compressed

            let mut symbols = Vec::with_capacity(corrections.len());
            for &c in &corrections {
                symbols.push(signed_to_symbol(c));
            }
            encode_symbols(&symbols, *num_components, out);
            transform.write_transform_data(out);
        }
    }
}

// ============================================================================
// Edgebreaker Decoder
// ============================================================================

struct AttDecoderMeta {
    att_data_id: i8,
    _decoder_type: u8,
    traversal_method: u8,
    headers: Vec<SeqAttrHeader>,
}

pub fn decode_edgebreaker(input: &mut DecoderBuffer<'_>) -> Result<DracoMesh, DracoError> {
    let traversal_type = input.read_u8()?;
    let num_encoded_vertices = input.read_varint_u32()? as usize;
    let num_faces = input.read_varint_u32()? as usize;
    let num_attribute_data = input.read_u8()? as usize;
    let num_encoded_symbols = input.read_varint_u32()? as usize;
    let num_encoded_split_symbols = input.read_varint_u32()? as usize;

    // 1. Decode topology split events
    let num_split_events = input.read_varint_u32()? as usize;
    let mut split_events = Vec::with_capacity(num_split_events);
    if num_split_events > 0 {
        let mut last_id = 0u32;
        for _ in 0..num_split_events {
            let source_delta = input.read_varint_u32()?;
            let split_delta = input.read_varint_u32()?;
            last_id = last_id
                .checked_add(source_delta)
                .ok_or(DracoError::InvalidBitstream("split source_id overflow"))?;
            let split_id = last_id
                .checked_sub(split_delta)
                .ok_or(DracoError::InvalidBitstream("split_id underflow"))?;
            split_events.push(TopologySplitEvent {
                source_symbol_id: last_id,
                split_symbol_id: split_id,
                source_edge: 0,
            });
        }
        input.start_bit_decoding(false)?;
        for ev in &mut split_events {
            ev.source_edge = input.read_bits(1)? as u8;
        }
        input.end_bit_decoding();
    }

    // 2. Decode connectivity symbols + start face configs + optional seam bitstreams
    let (mut ct, init_corners, seam_corner_tables) = match traversal_type {
        EB_STANDARD_ENCODING => decode_eb_standard_connectivity(
            input,
            num_encoded_vertices,
            num_faces,
            num_attribute_data,
            num_encoded_symbols,
            num_encoded_split_symbols,
            &split_events,
        )?,
        EB_VALENCE_ENCODING => decode_eb_valence_connectivity(
            input,
            num_encoded_vertices,
            num_faces,
            num_attribute_data,
            num_encoded_symbols,
            num_encoded_split_symbols,
            &split_events,
        )?,
        _ => {
            return Err(DracoError::UnsupportedFeature(
                "unsupported Edgebreaker traversal type",
            ));
        }
    };

    ct.recompute_vertex_info(ct.num_vertices);

    // 3. Decode attributes decoder metadata
    let num_att_decoders = input.read_u8()? as usize;
    let mut decoders_meta = Vec::with_capacity(num_att_decoders);
    for _ in 0..num_att_decoders {
        let att_data_id = input.read_i8()?;
        let decoder_type = input.read_u8()?;
        let traversal_method = input.read_u8()?;
        decoders_meta.push(AttDecoderMeta {
            att_data_id,
            _decoder_type: decoder_type,
            traversal_method,
            headers: Vec::new(),
        });
    }
    for dm in &mut decoders_meta {
        dm.headers = read_seq_attr_headers(input)?;
    }

    // Build traversal orders for each decoder (exact Draco MeshTraversalSequencer:
    // iterates corners 0, 3, 6, ... in decoder face creation order!)
    let _ = init_corners;
    let face_order_corners: Vec<u32> = (0..ct.num_faces as u32).map(|f| f * 3).collect();
    let mut traversals: Vec<TraversalOrder> = Vec::with_capacity(num_att_decoders);
    for dm in &decoders_meta {
        let active_ct: &CornerTable = if dm.att_data_id < 0 {
            &ct
        } else {
            let idx = dm.att_data_id as usize;
            seam_corner_tables
                .get(idx)
                .ok_or(DracoError::InvalidBitstream("invalid att_data_id"))?
        };
        let trav = match dm.traversal_method {
            TRAVERSAL_DEPTH_FIRST => depth_first_traverse(active_ct, &face_order_corners),
            TRAVERSAL_PREDICTION_DEGREE => prediction_degree_traverse(active_ct, &face_order_corners),
            _ => {
                return Err(DracoError::UnsupportedFeature(
                    "unsupported mesh traversal method",
                ));
            }
        };
        traversals.push(trav);
    }

    // 4 & 5. Per-decoder decode: for each decoder in order, decode ALL its portable attributes
    //        AND THEN ALL its portable transform data (exact Draco `PointCloudDecoder::DecodeAllAttributes`
    //        order — required because secondary decoders like NORMAL/TEXCOORD may depend on
    //        already-decoded POSITION data!).
    let mut raw_attrs_per_decoder = Vec::with_capacity(num_att_decoders);
    // Keep POSITION portable integer values (and its traversal/corner-table) for dependent
    // predictors like `PREDICTION_GEOMETRIC_NORMAL` and `PREDICTION_TEX_COORDS_PORTABLE`!
    let mut pos_values: Option<(Vec<i32>, usize)> = None; // (values in trav0 order, decoder_idx)

    for (d_idx, dm) in decoders_meta.iter().enumerate() {
        let active_ct: &CornerTable = if dm.att_data_id < 0 {
            &ct
        } else {
            &seam_corner_tables[dm.att_data_id as usize]
        };
        let trav = &traversals[d_idx];
        let num_entries = trav.encoding_order.len();

        // Phase A: Decode portable attributes for decoder `d_idx`
        let mut dec_portables = Vec::with_capacity(dm.headers.len());
        for h in &dm.headers {
            let p = decode_eb_attribute_portable(
                h,
                num_entries,
                active_ct,
                trav,
                &ct,
                &traversals[0],
                pos_values.as_ref().map(|(v, _)| v.as_slice()),
                input,
            )?;
            if h.attribute_type == crate::AttributeType::Position && pos_values.is_none() {
                if let PortableAttrData::Integers { ref values, .. } = p {
                    pos_values = Some((values.clone(), d_idx));
                }
            }
            dec_portables.push(p);
        }

        // Phase B: Decode portable transform data for decoder `d_idx`
        let mut attrs = Vec::with_capacity(dm.headers.len());
        for (h, p) in dm.headers.iter().zip(dec_portables.into_iter()) {
            attrs.push(decode_and_apply_portable_transform(h, p, input)?);
        }
        raw_attrs_per_decoder.push(attrs);
    }

    // 6. Unify corners into final glTF-ready single-index vertex buffer!
    //    If all decoders share the same connectivity (no seams split any vertex), we simply
    //    map every corner directly to `trav0.vertex_to_data_id[ct.vertex(c)]` — zero duplication!
    //    If any secondary attribute has seams (different vertex IDs at the same position corner),
    //    we deduplicate unique tuples `(v_dec0, v_dec1, ...)` across all corners in O(F)!
    build_unified_mesh(&ct, &seam_corner_tables, &decoders_meta, &traversals, raw_attrs_per_decoder)
}

fn decode_eb_standard_connectivity(
    input: &mut DecoderBuffer<'_>,
    num_encoded_vertices: usize,
    num_faces: usize,
    num_attribute_data: usize,
    num_encoded_symbols: usize,
    _num_encoded_split_symbols: usize,
    split_events: &[TopologySplitEvent],
) -> Result<(CornerTable, Vec<u32>, Vec<CornerTable>), DracoError> {
    // Read CLERS symbol bit buffer
    let sym_bytes_len = input.read_varint_u32()? as usize;
    let sym_bytes = input.read_bytes(sym_bytes_len)?;
    let mut sym_buf = DecoderBuffer::new(sym_bytes);
    sym_buf.start_bit_decoding(false)?;
    let mut symbols = Vec::with_capacity(num_encoded_symbols);
    for _ in 0..num_encoded_symbols {
        let b0 = sym_buf.read_bits(1)?;
        if b0 == 0 {
            symbols.push(TOPOLOGY_C);
        } else {
            let hi = sym_buf.read_bits(2)?;
            symbols.push((b0 | (hi << 1)) as u8);
        }
    }
    sym_buf.end_bit_decoding();

    // Start face configuration bit decoder
    let mut start_face_dec = RAnsBitDecoder::start_decoding(input)?;

    // Optional attribute connectivity (seam) bit decoders
    let mut seam_decoders = Vec::with_capacity(num_attribute_data);
    for _ in 0..num_attribute_data {
        seam_decoders.push(RAnsBitDecoder::start_decoding(input)?);
    }

    reconstruct_connectivity_from_symbols(
        &symbols,
        num_encoded_vertices,
        num_faces,
        split_events,
        &mut start_face_dec,
        &mut seam_decoders,
    )
}

/// Valence Edgebreaker connectivity decoder (`MESH_EDGEBREAKER_VALENCE_ENCODING = 2`).
fn decode_eb_valence_connectivity(
    input: &mut DecoderBuffer<'_>,
    num_encoded_vertices: usize,
    num_faces: usize,
    num_attribute_data: usize,
    num_encoded_symbols: usize,
    _num_encoded_split_symbols: usize,
    split_events: &[TopologySplitEvent],
) -> Result<(CornerTable, Vec<u32>, Vec<CornerTable>), DracoError> {
    const MIN_VALENCE: i32 = 2;
    const MAX_VALENCE: i32 = 7;
    const NUM_CONTEXTS: usize = (MAX_VALENCE - MIN_VALENCE + 1) as usize;
    const SYM_TO_TOPO: [u8; 5] = [TOPOLOGY_C, TOPOLOGY_S, TOPOLOGY_L, TOPOLOGY_R, TOPOLOGY_E];

    // 1. Start face config & attribute seam bit decoders
    let mut start_face_dec = RAnsBitDecoder::start_decoding(input)?;
    let mut seam_decoders = Vec::with_capacity(num_attribute_data);
    for _ in 0..num_attribute_data {
        seam_decoders.push(RAnsBitDecoder::start_decoding(input)?);
    }

    // 2. Decode the 6 valence context symbol streams
    let mut ctx_syms: [Vec<u32>; NUM_CONTEXTS] = Default::default();
    for ctx in &mut ctx_syms {
        let cnt = input.read_varint_u32()? as usize;
        if cnt > 0 {
            *ctx = decode_symbols(cnt, 1, input)?;
        }
    }

    // 3. Reconstruct connectivity on the fly while tracking active vertex valence!
    let mut ct = CornerTable::with_faces(num_faces, num_encoded_vertices + num_encoded_symbols);
    let num_seam = seam_decoders.len();
    let mut seam_edges: Vec<Vec<bool>> = (0..num_seam)
        .map(|_| vec![false; num_faces * 3])
        .collect();
    let mut vertex_valences: Vec<i32> = Vec::with_capacity(num_encoded_vertices + num_encoded_symbols);

    let mut active_stack: Vec<u32> = Vec::with_capacity(64);
    let mut next_face: u32 = 0;
    let mut next_vert: u32 = 0;
    let mut split_ev_idx = split_events.len();
    let mut saved_splits: Vec<(u32, u32)> = Vec::with_capacity(split_events.len());
    let mut active_context: i32 = -1;

    let read_seam_edge = |c0: u32,
                          c1: u32,
                          seam_decoders: &mut [RAnsBitDecoder<'_>],
                          seam_edges: &mut [Vec<bool>]|
     -> Result<(), DracoError> {
        for a in 0..seam_decoders.len() {
            if seam_decoders[a].decode_next_bit()? {
                seam_edges[a][c0 as usize] = true;
                seam_edges[a][c1 as usize] = true;
            }
        }
        Ok(())
    };

    for i in 0..num_encoded_symbols {
        let sym_id = (num_encoded_symbols - 1 - i) as u32;
        let sym = if active_context < 0 {
            TOPOLOGY_E
        } else {
            let s = ctx_syms[active_context as usize]
                .pop()
                .ok_or(DracoError::InvalidBitstream("valence context underflow"))?;
            if (s as usize) >= SYM_TO_TOPO.len() {
                return Err(DracoError::InvalidBitstream("invalid valence symbol"));
            }
            SYM_TO_TOPO[s as usize]
        };

        if next_face as usize >= num_faces {
            return Err(DracoError::InvalidBitstream("more symbols than num_faces"));
        }
        let new_c = next_face * 3;
        let next_c = new_c + 1;
        let prev_c = new_c + 2;
        next_face += 1;

        match sym {
            TOPOLOGY_E => {
                ct.corner_to_vertex[new_c as usize] = next_vert;
                ct.corner_to_vertex[next_c as usize] = next_vert + 1;
                ct.corner_to_vertex[prev_c as usize] = next_vert + 2;
                vertex_valences.push(2);
                vertex_valences.push(2);
                vertex_valences.push(2);
                next_vert += 3;
                active_stack.push(new_c);
            }
            TOPOLOGY_R => {
                let corner_l = active_stack
                    .pop()
                    .ok_or(DracoError::InvalidBitstream("EB valence R empty stack"))?;
                ct.set_opposite(prev_c, corner_l);
                read_seam_edge(prev_c, corner_l, &mut seam_decoders, &mut seam_edges)?;
                let v_new = ct.vertex(prev(corner_l));
                let v_next = ct.vertex(next(corner_l));
                ct.corner_to_vertex[new_c as usize] = v_new;
                ct.corner_to_vertex[next_c as usize] = v_next;
                ct.corner_to_vertex[prev_c as usize] = next_vert;
                vertex_valences[v_new as usize] += 1;
                vertex_valences[v_next as usize] += 1;
                vertex_valences.push(2);
                next_vert += 1;
                active_stack.push(new_c);
            }
            TOPOLOGY_L => {
                let corner_r = active_stack
                    .pop()
                    .ok_or(DracoError::InvalidBitstream("EB valence L empty stack"))?;
                ct.set_opposite(next_c, corner_r);
                read_seam_edge(next_c, corner_r, &mut seam_decoders, &mut seam_edges)?;
                let v_new = ct.vertex(next(corner_r));
                let v_prev = ct.vertex(prev(corner_r));
                ct.corner_to_vertex[new_c as usize] = v_new;
                ct.corner_to_vertex[prev_c as usize] = v_prev;
                ct.corner_to_vertex[next_c as usize] = next_vert;
                vertex_valences[v_new as usize] += 1;
                vertex_valences[v_prev as usize] += 1;
                vertex_valences.push(2);
                next_vert += 1;
                active_stack.push(new_c);
            }
            TOPOLOGY_C => {
                let corner_r = active_stack
                    .pop()
                    .ok_or(DracoError::InvalidBitstream("EB valence C empty stack"))?;
                let mut c = next(corner_r);
                let mut steps = 0usize;
                loop {
                    let sr = ct.swing_right(c);
                    if sr == INVALID || sr == next(corner_r) || steps > num_faces {
                        break;
                    }
                    c = sr;
                    steps += 1;
                }
                let corner_l = next(c);
                ct.set_opposite(next_c, corner_r);
                ct.set_opposite(prev_c, corner_l);
                read_seam_edge(next_c, corner_r, &mut seam_decoders, &mut seam_edges)?;
                read_seam_edge(prev_c, corner_l, &mut seam_decoders, &mut seam_edges)?;
                let v_new = ct.vertex(next(corner_r));
                let v_prev = ct.vertex(prev(corner_r));
                let v_next = ct.vertex(next(corner_l));
                ct.corner_to_vertex[new_c as usize] = v_new;
                ct.corner_to_vertex[prev_c as usize] = v_prev;
                ct.corner_to_vertex[next_c as usize] = v_next;
                vertex_valences[v_next as usize] += 1;
                vertex_valences[v_prev as usize] += 1;
                active_stack.push(new_c);
            }
            TOPOLOGY_S => {
                let corner_r = active_stack
                    .pop()
                    .ok_or(DracoError::InvalidBitstream("EB valence S empty stack (r)"))?;
                let corner_l = if let Some(pos) =
                    saved_splits.iter().rposition(|&(sid, _)| sid == sym_id)
                {
                    saved_splits.swap_remove(pos).1
                } else {
                    active_stack
                        .pop()
                        .ok_or(DracoError::InvalidBitstream("EB valence S empty stack (l)"))?
                };
                ct.set_opposite(next_c, corner_r);
                ct.set_opposite(prev_c, corner_l);
                read_seam_edge(next_c, corner_r, &mut seam_decoders, &mut seam_edges)?;
                read_seam_edge(prev_c, corner_l, &mut seam_decoders, &mut seam_edges)?;

                let v_keep = ct.vertex(next(corner_r));
                let v_drop = ct.vertex(prev(corner_l));
                if v_keep != v_drop {
                    let start_c = prev(corner_l);
                    let mut cur = start_c;
                    let mut steps = 0usize;
                    loop {
                        let sr = ct.swing_right(cur);
                        if sr == INVALID || sr == start_c || steps > num_faces {
                            break;
                        }
                        cur = sr;
                        steps += 1;
                    }
                    let fan_start = cur;
                    steps = 0;
                    loop {
                        if ct.corner_to_vertex[cur as usize] == v_drop {
                            ct.corner_to_vertex[cur as usize] = v_keep;
                        }
                        let sl = ct.swing_left(cur);
                        if sl == INVALID || sl == fan_start || steps > num_faces {
                            break;
                        }
                        cur = sl;
                        steps += 1;
                    }
                    vertex_valences[v_keep as usize] += vertex_valences[v_drop as usize];
                }
                let v_prev = ct.vertex(prev(corner_r));
                let v_next = ct.vertex(next(corner_l));
                ct.corner_to_vertex[new_c as usize] = v_keep;
                ct.corner_to_vertex[prev_c as usize] = v_prev;
                ct.corner_to_vertex[next_c as usize] = v_next;
                vertex_valences[v_next as usize] += 1;
                vertex_valences[v_prev as usize] += 1;
                active_stack.push(new_c);
            }
            _ => unreachable!(),
        }

        // Update active valence context from `next(new_c)` (active vertex on gate edge)!
        let active_v = ct.vertex(next_c) as usize;
        let clamped = vertex_valences[active_v].clamp(MIN_VALENCE, MAX_VALENCE);
        active_context = clamped - MIN_VALENCE;

        while split_ev_idx > 0 && split_events[split_ev_idx - 1].source_symbol_id == sym_id {
            split_ev_idx -= 1;
            let ev = split_events[split_ev_idx];
            let split_c = if ev.source_edge == LEFT_FACE_EDGE {
                prev_c
            } else {
                next_c
            };
            saved_splits.push((ev.split_symbol_id, split_c));
        }
    }

    finalize_eb_connectivity(
        ct,
        active_stack,
        next_face,
        next_vert,
        num_faces,
        &mut start_face_dec,
        &mut seam_decoders,
        &mut seam_edges,
    )
}

fn reconstruct_connectivity_from_symbols(
    symbols: &[u8],
    num_encoded_vertices: usize,
    num_faces: usize,
    split_events: &[TopologySplitEvent],
    start_face_dec: &mut RAnsBitDecoder<'_>,
    seam_decoders: &mut [RAnsBitDecoder<'_>],
) -> Result<(CornerTable, Vec<u32>, Vec<CornerTable>), DracoError> {
    let mut ct = CornerTable::with_faces(num_faces, num_encoded_vertices + symbols.len());
    let num_seam = seam_decoders.len();
    // Track seam half-edges for each attribute data ID (true = seam / NOT glued across this edge)
    let mut seam_edges: Vec<Vec<bool>> = (0..num_seam)
        .map(|_| vec![false; num_faces * 3])
        .collect();

    let mut active_stack: Vec<u32> = Vec::with_capacity(64);
    let mut next_face: u32 = 0;
    let mut next_vert: u32 = 0;

    // Split events are sorted by source_symbol_id ascending; as sym_id counts down, pop from back!
    let mut split_ev_idx = split_events.len();
    // Saved split corners keyed by split_symbol_id -> corner
    let mut saved_splits: Vec<(u32, u32)> = Vec::with_capacity(split_events.len());

    let read_seam_edge = |c0: u32,
                              c1: u32,
                              seam_decoders: &mut [RAnsBitDecoder<'_>],
                              seam_edges: &mut [Vec<bool>]|
     -> Result<(), DracoError> {
        for a in 0..seam_decoders.len() {
            if seam_decoders[a].decode_next_bit()? {
                seam_edges[a][c0 as usize] = true;
                seam_edges[a][c1 as usize] = true;
            }
        }
        Ok(())
    };

    let n_syms = symbols.len();
    for (i, &sym) in symbols.iter().enumerate() {
        let sym_id = (n_syms - 1 - i) as u32;
        if next_face as usize >= num_faces {
            return Err(DracoError::InvalidBitstream("more symbols than num_faces"));
        }
        let new_c = next_face * 3;
        let next_c = new_c + 1;
        let prev_c = new_c + 2;
        next_face += 1;

        match sym {
            TOPOLOGY_E => {
                ct.corner_to_vertex[new_c as usize] = next_vert;
                ct.corner_to_vertex[next_c as usize] = next_vert + 1;
                ct.corner_to_vertex[prev_c as usize] = next_vert + 2;
                next_vert += 3;
                active_stack.push(new_c);
            }
            TOPOLOGY_R => {
                // Forward R stepped into Left(c), so stack top is LEFT neighbor -> glue to prev_c!
                let corner_l = active_stack
                    .pop()
                    .ok_or(DracoError::InvalidBitstream("EB R empty stack"))?;
                ct.set_opposite(prev_c, corner_l);
                read_seam_edge(prev_c, corner_l, seam_decoders, &mut seam_edges)?;
                ct.corner_to_vertex[new_c as usize] = ct.vertex(prev(corner_l));
                ct.corner_to_vertex[next_c as usize] = ct.vertex(next(corner_l));
                ct.corner_to_vertex[prev_c as usize] = next_vert;
                next_vert += 1;
                active_stack.push(new_c);
            }
            TOPOLOGY_L => {
                // Forward L stepped into Right(c), so stack top is RIGHT neighbor -> glue to next_c!
                let corner_r = active_stack
                    .pop()
                    .ok_or(DracoError::InvalidBitstream("EB L empty stack"))?;
                ct.set_opposite(next_c, corner_r);
                read_seam_edge(next_c, corner_r, seam_decoders, &mut seam_edges)?;
                ct.corner_to_vertex[new_c as usize] = ct.vertex(next(corner_r));
                ct.corner_to_vertex[prev_c as usize] = ct.vertex(prev(corner_r));
                ct.corner_to_vertex[next_c as usize] = next_vert;
                next_vert += 1;
                active_stack.push(new_c);
            }
            TOPOLOGY_C => {
                // Forward C stepped into Right(c), so stack top is RIGHT neighbor -> glue to next_c!
                let corner_r = active_stack
                    .pop()
                    .ok_or(DracoError::InvalidBitstream("EB C empty stack"))?;
                // Swing RIGHT from next(corner_r) around vertex(next(corner_r)) to find the
                // open boundary edge at the other end of the fan!
                // When swing_right(c) == INVALID, opposite(next(c)) == INVALID -> corner_l = next(c).
                let mut c = next(corner_r);
                let mut steps = 0usize;
                loop {
                    let sr = ct.swing_right(c);
                    if sr == INVALID || sr == next(corner_r) || steps > num_faces {
                        break;
                    }
                    c = sr;
                    steps += 1;
                }
                let corner_l = next(c);
                ct.set_opposite(next_c, corner_r);
                ct.set_opposite(prev_c, corner_l);
                read_seam_edge(next_c, corner_r, seam_decoders, &mut seam_edges)?;
                read_seam_edge(prev_c, corner_l, seam_decoders, &mut seam_edges)?;
                ct.corner_to_vertex[new_c as usize] = ct.vertex(next(corner_r));
                ct.corner_to_vertex[prev_c as usize] = ct.vertex(prev(corner_r));
                ct.corner_to_vertex[next_c as usize] = ct.vertex(next(corner_l));
                active_stack.push(new_c);
            }
            TOPOLOGY_S => {
                let corner_r = active_stack
                    .pop()
                    .ok_or(DracoError::InvalidBitstream("EB S empty stack (right)"))?;
                let corner_l = if let Some(pos) =
                    saved_splits.iter().rposition(|&(sid, _)| sid == sym_id)
                {
                    saved_splits.swap_remove(pos).1
                } else {
                    active_stack
                        .pop()
                        .ok_or(DracoError::InvalidBitstream("EB S empty stack (left)"))?
                };

                ct.set_opposite(next_c, corner_r);
                ct.set_opposite(prev_c, corner_l);
                read_seam_edge(next_c, corner_r, seam_decoders, &mut seam_edges)?;
                read_seam_edge(prev_c, corner_l, seam_decoders, &mut seam_edges)?;

                let v_keep = ct.vertex(next(corner_r));
                let v_drop = ct.vertex(prev(corner_l));
                if v_keep != v_drop {
                    // Replace v_drop with v_keep across the fan of prev(corner_l)
                    let start_c = prev(corner_l);
                    let mut cur = start_c;
                    let mut steps = 0usize;
                    loop {
                        let sr = ct.swing_right(cur);
                        if sr == INVALID || sr == start_c || steps > num_faces {
                            break;
                        }
                        cur = sr;
                        steps += 1;
                    }
                    let fan_start = cur;
                    steps = 0;
                    loop {
                        if ct.corner_to_vertex[cur as usize] == v_drop {
                            ct.corner_to_vertex[cur as usize] = v_keep;
                        }
                        let sl = ct.swing_left(cur);
                        if sl == INVALID || sl == fan_start || steps > num_faces {
                            break;
                        }
                        cur = sl;
                        steps += 1;
                    }
                }

                ct.corner_to_vertex[new_c as usize] = v_keep;
                ct.corner_to_vertex[prev_c as usize] = ct.vertex(prev(corner_r));
                ct.corner_to_vertex[next_c as usize] = ct.vertex(next(corner_l));
                active_stack.push(new_c);
            }
            _ => {
                return Err(DracoError::InvalidBitstream("invalid CLERS symbol"));
            }
        }

        // Check if one or more topology split events originate at this sym_id!
        // With Left(c) = opp(prev(c)) and Right(c) = opp(next(c)):
        // LEFT_FACE_EDGE -> prev_c, RIGHT_FACE_EDGE -> next_c!
        while split_ev_idx > 0 && split_events[split_ev_idx - 1].source_symbol_id == sym_id {
            split_ev_idx -= 1;
            let ev = split_events[split_ev_idx];
            let split_c = if ev.source_edge == LEFT_FACE_EDGE {
                prev_c
            } else {
                next_c
            };
            saved_splits.push((ev.split_symbol_id, split_c));
        }
    }

    finalize_eb_connectivity(
        ct,
        active_stack,
        next_face,
        next_vert,
        num_faces,
        start_face_dec,
        seam_decoders,
        &mut seam_edges,
    )
}

#[allow(clippy::too_many_arguments)]
fn finalize_eb_connectivity(
    mut ct: CornerTable,
    mut active_stack: Vec<u32>,
    mut next_face: u32,
    next_vert: u32,
    num_faces: usize,
    start_face_dec: &mut RAnsBitDecoder<'_>,
    seam_decoders: &mut [RAnsBitDecoder<'_>],
    seam_edges: &mut [Vec<bool>],
) -> Result<(CornerTable, Vec<u32>, Vec<CornerTable>), DracoError> {
    let num_seam = seam_decoders.len();
    let read_seam_edge = |c0: u32,
                          c1: u32,
                          seam_decoders: &mut [RAnsBitDecoder<'_>],
                          seam_edges: &mut [Vec<bool>]|
     -> Result<(), DracoError> {
        for a in 0..seam_decoders.len() {
            if seam_decoders[a].decode_next_bit()? {
                seam_edges[a][c0 as usize] = true;
                seam_edges[a][c1 as usize] = true;
            }
        }
        Ok(())
    };

    // Close each connected component remaining on active_stack (popped in forward component order!)
    let mut init_corners = Vec::with_capacity(active_stack.len());
    while let Some(c) = active_stack.pop() {
        let is_interior = start_face_dec.decode_next_bit()?;
        if is_interior {
            if next_face as usize >= num_faces {
                return Err(DracoError::InvalidBitstream(
                    "interior start face exceeds num_faces",
                ));
            }
            let new_c = next_face * 3;
            let next_c = new_c + 1;
            let prev_c = new_c + 2;
            next_face += 1;

            let mut cr = next(c);
            let mut steps = 0usize;
            loop {
                let sr = ct.swing_right(cr);
                if sr == INVALID || sr == next(c) || steps > num_faces {
                    break;
                }
                cr = sr;
                steps += 1;
            }
            let opp_prev = next(cr);

            let mut cl = prev(c);
            steps = 0;
            loop {
                let sl = ct.swing_left(cl);
                if sl == INVALID || sl == prev(c) || steps > num_faces {
                    break;
                }
                cl = sl;
                steps += 1;
            }
            let opp_next = prev(cl);

            ct.set_opposite(new_c, c);
            ct.set_opposite(next_c, opp_prev);
            ct.set_opposite(prev_c, opp_next);
            read_seam_edge(new_c, c, seam_decoders, seam_edges)?;
            read_seam_edge(next_c, opp_prev, seam_decoders, seam_edges)?;
            read_seam_edge(prev_c, opp_next, seam_decoders, seam_edges)?;

            ct.corner_to_vertex[next_c as usize] = ct.vertex(prev(c));
            ct.corner_to_vertex[prev_c as usize] = ct.vertex(next(c));
            ct.corner_to_vertex[new_c as usize] = ct.vertex(prev(cr));

            init_corners.push(new_c);
        } else {
            init_corners.push(c);
        }
    }

    // Compact vertex IDs (removing IDs merged away by `S`)
    let mut remap = vec![INVALID; next_vert as usize];
    let mut compact_count = 0u32;
    for v in &mut ct.corner_to_vertex {
        if *v == INVALID {
            continue;
        }
        let r = remap[*v as usize];
        if r == INVALID {
            remap[*v as usize] = compact_count;
            *v = compact_count;
            compact_count += 1;
        } else {
            *v = r;
        }
    }
    ct.num_vertices = compact_count as usize;

    // Build per-attribute seam corner tables if num_attribute_data > 0
    let mut seam_cts = Vec::with_capacity(num_seam);
    for a in 0..num_seam {
        let mut sct = ct.clone();
        let mut any_seam = false;
        for c in 0..sct.num_corners() {
            if seam_edges[a][c] {
                sct.opposite_corners[c] = INVALID;
                any_seam = true;
            }
        }
        if any_seam {
            let nc = sct.num_corners();
            let mut visited = vec![false; nc];
            let mut new_v_count = 0u32;
            for c in 0..nc as u32 {
                if visited[c as usize] || sct.corner_to_vertex[c as usize] == INVALID {
                    continue;
                }
                let mut cur = c;
                loop {
                    let sr = sct.swing_right(cur);
                    if sr == INVALID || sr == c {
                        break;
                    }
                    cur = sr;
                }
                let vid = new_v_count;
                new_v_count += 1;
                let fan_start = cur;
                loop {
                    visited[cur as usize] = true;
                    sct.corner_to_vertex[cur as usize] = vid;
                    let sl = sct.swing_left(cur);
                    if sl == INVALID || sl == fan_start {
                        break;
                    }
                    cur = sl;
                }
            }
            sct.recompute_vertex_info(new_v_count as usize);
        } else {
            sct.recompute_vertex_info(ct.num_vertices);
        }
        seam_cts.push(sct);
    }

    Ok((ct, init_corners, seam_cts))
}

fn decode_eb_attribute_portable(
    header: &SeqAttrHeader,
    num_entries: usize,
    ct: &CornerTable,
    trav: &TraversalOrder,
    pos_ct: &CornerTable,
    pos_trav: &TraversalOrder,
    pos_values: Option<&[i32]>,
    input: &mut DecoderBuffer<'_>,
) -> Result<PortableAttrData, DracoError> {
    match header.decoder_type {
        SEQ_ATTR_GENERIC => {
            let total_bytes = num_entries
                .checked_mul(usize::from(header.num_components))
                .and_then(|v| v.checked_mul(header.data_type.byte_size()))
                .ok_or(DracoError::InvalidBitstream("attribute size overflow"))?;
            Ok(PortableAttrData::RawBytes(
                input.read_bytes(total_bytes)?.to_vec(),
            ))
        }
        SEQ_ATTR_INTEGER | SEQ_ATTR_QUANTIZATION | SEQ_ATTR_NORMALS => {
            let portable_nc = if header.decoder_type == SEQ_ATTR_NORMALS {
                2usize
            } else {
                usize::from(header.num_components)
            };
            let num_values = num_entries
                .checked_mul(portable_nc)
                .ok_or(DracoError::InvalidBitstream("attribute value count overflow"))?;

            let pred_scheme = input.read_i8()?;
            let transform_type = if pred_scheme != PREDICTION_NONE {
                Some(input.read_i8()?)
            } else {
                None
            };

            let raw_symbols = decode_integer_values(num_values, portable_nc, input)?;
            let mut values = vec![0i32; num_values];

            if pred_scheme == PREDICTION_NONE {
                let is_unsigned = matches!(
                    header.data_type,
                    crate::DataType::UInt8 | crate::DataType::UInt16 | crate::DataType::UInt32
                ) && header.decoder_type == SEQ_ATTR_INTEGER;
                if is_unsigned {
                    for (dst, src) in values.iter_mut().zip(raw_symbols) {
                        *dst = src as i32;
                    }
                } else {
                    for (dst, src) in values.iter_mut().zip(raw_symbols) {
                        *dst = symbol_to_signed(src);
                    }
                }
            } else {
                let tt = transform_type.unwrap();
                let corrections_positive = tt
                    == crate::prediction::PREDICTION_TRANSFORM_NORMAL_OCTAHEDRON_CANONICALIZED;
                if corrections_positive {
                    for (dst, src) in values.iter_mut().zip(raw_symbols) {
                        *dst = src as i32;
                    }
                } else {
                    for (dst, src) in values.iter_mut().zip(raw_symbols) {
                        *dst = symbol_to_signed(src);
                    }
                }

                match pred_scheme {
                    PREDICTION_DIFFERENCE => {
                        let transform = PredictionTransform::read_transform_data(tt, input)?;
                        decode_difference_prediction(&mut values, portable_nc, &transform);
                    }
                    PREDICTION_PARALLELOGRAM => {
                        let transform = PredictionTransform::read_transform_data(tt, input)?;
                        decode_parallelogram_prediction(
                            &mut values,
                            portable_nc,
                            ct,
                            trav,
                            &transform,
                        );
                    }
                    PREDICTION_CONSTRAINED_MULTI_PARALLELOGRAM => {
                        decode_constrained_multi_parallelogram(
                            &mut values,
                            portable_nc,
                            ct,
                            trav,
                            tt,
                            input,
                        )?;
                    }
                    PREDICTION_TEX_COORDS_PORTABLE => {
                        let pv = pos_values.ok_or(DracoError::InvalidBitstream(
                            "PREDICTION_TEX_COORDS_PORTABLE missing POSITION data",
                        ))?;
                        let transform = PredictionTransform::read_transform_data(tt, input)?;
                        decode_tex_coords_portable(
                            &mut values,
                            ct,
                            trav,
                            pos_ct,
                            pos_trav,
                            pv,
                            &transform,
                            input,
                        )?;
                    }
                    PREDICTION_GEOMETRIC_NORMAL => {
                        let pv = pos_values.ok_or(DracoError::InvalidBitstream(
                            "PREDICTION_GEOMETRIC_NORMAL missing POSITION data",
                        ))?;
                        let transform = PredictionTransform::read_transform_data(tt, input)?;
                        decode_geometric_normal(
                            &mut values,
                            ct,
                            trav,
                            pos_ct,
                            pos_trav,
                            pv,
                            &transform,
                            input,
                        )?;
                    }
                    _ => {
                        return Err(DracoError::UnsupportedFeature(
                            "unsupported Edgebreaker prediction scheme",
                        ));
                    }
                }
            }

            Ok(PortableAttrData::Integers {
                values,
                num_components: portable_nc,
            })
        }
        _ => Err(DracoError::UnsupportedFeature(
            "unknown Edgebreaker attribute decoder type",
        )),
    }
}

/// Convert a 3D integer/float vector `(nx, ny, nz)` into quantized octahedral coords `(s, t)`
/// matching Draco `OctahedronToolBox::FloatVectorToQuantizedOctahedralCoords`.
fn vector_to_octahedral_coords(nx: i64, ny: i64, nz: i64, center_val: i32) -> [i32; 2] {
    let abs_sum = nx.abs() + ny.abs() + nz.abs();
    let (mut sx, mut sy, mut sz) = if abs_sum > 0 {
        let inv = 1.0 / (abs_sum as f64);
        (nx as f64 * inv, ny as f64 * inv, nz as f64 * inv)
    } else {
        (1.0, 0.0, 0.0)
    };
    // Draco OctahedronToolBox uses x as the "up" axis (`1 - |s| - |t|`), y -> s, z -> t!
    let (mut s, mut t) = (sy, sz);
    if sx < 0.0 {
        let old_s = s;
        s = (1.0 - t.abs()) * if old_s >= 0.0 { 1.0 } else { -1.0 };
        t = (1.0 - old_s.abs()) * if t >= 0.0 { 1.0 } else { -1.0 };
    }
    let _ = (&mut sx, &mut sy, &mut sz);
    let mut si = (s * f64::from(center_val)).ceil() as i32;
    let mut ti = (t * f64::from(center_val)).ceil() as i32;
    // Exact Draco `CanonicalizeIntegerVector` (preserves 3D vector sign on square edges!):
    if (si == center_val && ti == center_val)
        || (si == -center_val && ti == center_val)
        || (si == center_val && ti == -center_val)
    {
        si = -center_val;
        ti = -center_val;
    } else if si == center_val && ti < 0 {
        ti = -ti;
    } else if si == -center_val && ti < 0 {
        ti = -ti;
    } else if ti == center_val && si < 0 {
        si = -si;
    } else if ti == -center_val && si < 0 {
        si = -si;
    }
    [
        (si + center_val).clamp(0, center_val * 2),
        (ti + center_val).clamp(0, center_val * 2),
    ]
}

/// Decode `PREDICTION_GEOMETRIC_NORMAL` (scheme = 6) with `NormalOctahedronCanonicalized`.
#[allow(clippy::too_many_arguments)]
fn decode_geometric_normal(
    values: &mut [i32],
    ct: &CornerTable,
    trav: &TraversalOrder,
    pos_ct: &CornerTable,
    pos_trav: &TraversalOrder,
    pos_values: &[i32],
    transform: &PredictionTransform,
    input: &mut DecoderBuffer<'_>,
) -> Result<(), DracoError> {
    let mut flip_dec = RAnsBitDecoder::start_decoding(input)?;
    let center_val = match *transform {
        PredictionTransform::NormalOctahedronCanonicalized { center_value, .. } => center_value,
        _ => {
            return Err(DracoError::InvalidBitstream(
                "PREDICTION_GEOMETRIC_NORMAL requires NormalOctahedronCanonicalized transform",
            ));
        }
    };

    let get_pos = |corner: u32| -> [i64; 3] {
        let pv = pos_ct.vertex(corner) as usize;
        let pd = pos_trav.vertex_to_data_id[pv] as usize;
        [
            i64::from(pos_values[pd * 3]),
            i64::from(pos_values[pd * 3 + 1]),
            i64::from(pos_values[pd * 3 + 2]),
        ]
    };

    let n = trav.encoding_order.len();
    for did in 0..n {
        let start_c = trav.data_id_to_corner[did];
        // Walk the 1-ring of triangles around `start_c` in `ct`, summing area-weighted normals!
        let mut cur = start_c;
        let mut steps = 0usize;
        loop {
            let sr = ct.swing_right(cur);
            if sr == INVALID || sr == start_c || steps > ct.num_faces {
                break;
            }
            cur = sr;
            steps += 1;
        }
        let fan_start = cur;
        let mut nx = 0i64;
        let mut ny = 0i64;
        let mut nz = 0i64;
        steps = 0;
        loop {
            let p0 = get_pos(cur);
            let p1 = get_pos(next(cur));
            let p2 = get_pos(prev(cur));
            let d1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let d2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
            nx += d1[1] * d2[2] - d1[2] * d2[1];
            ny += d1[2] * d2[0] - d1[0] * d2[2];
            nz += d1[0] * d2[1] - d1[1] * d2[0];
            let sl = ct.swing_left(cur);
            if sl == INVALID || sl == fan_start || steps > ct.num_faces {
                break;
            }
            cur = sl;
            steps += 1;
        }

        if flip_dec.decode_next_bit()? {
            nx = -nx;
            ny = -ny;
            nz = -nz;
        }
        let pred = vector_to_octahedral_coords(nx, ny, nz, center_val);
        let orig = transform.compute_original_octahedron(pred, [values[did * 2], values[did * 2 + 1]]);
        values[did * 2] = orig[0];
        values[did * 2 + 1] = orig[1];
    }

    Ok(())
}

/// Decode `PREDICTION_TEX_COORDS_PORTABLE` (scheme = 5).
#[allow(clippy::too_many_arguments)]
fn decode_tex_coords_portable(
    values: &mut [i32],
    ct: &CornerTable,
    trav: &TraversalOrder,
    pos_ct: &CornerTable,
    pos_trav: &TraversalOrder,
    pos_values: &[i32],
    transform: &PredictionTransform,
    input: &mut DecoderBuffer<'_>,
) -> Result<(), DracoError> {
    let num_orientations = input.read_varint_u32()? as usize;
    let mut orient_dec = RAnsBitDecoder::start_decoding(input)?;
    let mut orientations = Vec::with_capacity(num_orientations);
    for _ in 0..num_orientations {
        orientations.push(orient_dec.decode_next_bit()?);
    }
    let mut orient_idx = orientations.len();

    let get_pos = |corner: u32| -> [i64; 3] {
        let pv = pos_ct.vertex(corner) as usize;
        let pd = pos_trav.vertex_to_data_id[pv] as usize;
        [
            i64::from(pos_values[pd * 3]),
            i64::from(pos_values[pd * 3 + 1]),
            i64::from(pos_values[pd * 3 + 2]),
        ]
    };

    let n = trav.encoding_order.len();
    if n == 0 {
        return Ok(());
    }
    values[0] = transform.compute_original(0, values[0]);
    values[1] = transform.compute_original(0, values[1]);

    for did in 1..n {
        let c = trav.data_id_to_corner[did];
        let nc = next(c);
        let pc = prev(c);
        let vn = ct.vertex(nc);
        let vp = ct.vertex(pc);
        let dn = if vn != INVALID {
            trav.vertex_to_data_id[vn as usize]
        } else {
            INVALID
        };
        let dp = if vp != INVALID {
            trav.vertex_to_data_id[vp as usize]
        } else {
            INVALID
        };

        let pred = if dn < did as u32 && dp < did as u32 {
            let p_tip = get_pos(c);
            let p_next = get_pos(nc);
            let p_prev = get_pos(pc);
            let uv_next = [i64::from(values[dn as usize * 2]), i64::from(values[dn as usize * 2 + 1])];
            let uv_prev = [i64::from(values[dp as usize * 2]), i64::from(values[dp as usize * 2 + 1])];
            let tip_vec = [p_tip[0] - p_next[0], p_tip[1] - p_next[1], p_tip[2] - p_next[2]];
            let edge_vec = [p_prev[0] - p_next[0], p_prev[1] - p_next[1], p_prev[2] - p_next[2]];
            let edge_len2 = edge_vec[0] * edge_vec[0] + edge_vec[1] * edge_vec[1] + edge_vec[2] * edge_vec[2];
            if edge_len2 == 0 {
                [uv_next[0] as i32, uv_next[1] as i32]
            } else {
                let s = tip_vec[0] * edge_vec[0] + tip_vec[1] * edge_vec[1] + tip_vec[2] * edge_vec[2];
                let d_uv = [uv_prev[0] - uv_next[0], uv_prev[1] - uv_next[1]];
                // Orthogonal component in 3D
                let t2 = (tip_vec[0] * tip_vec[0] + tip_vec[1] * tip_vec[1] + tip_vec[2] * tip_vec[2])
                    .saturating_mul(edge_len2)
                    - s.saturating_mul(s);
                let t = if t2 > 0 { (t2 as f64).sqrt() } else { 0.0 };
                let orient = if orient_idx > 0 {
                    orient_idx -= 1;
                    orientations[orient_idx]
                } else {
                    true
                };
                let sign = if orient { 1.0 } else { -1.0 };
                let pu = uv_next[0] as f64
                    + (s as f64 * d_uv[0] as f64 + sign * t * (-d_uv[1] as f64)) / (edge_len2 as f64);
                let pv = uv_next[1] as f64
                    + (s as f64 * d_uv[1] as f64 + sign * t * (d_uv[0] as f64)) / (edge_len2 as f64);
                [pu.round() as i32, pv.round() as i32]
            }
        } else {
            [values[(did - 1) * 2], values[(did - 1) * 2 + 1]]
        };

        values[did * 2] = transform.compute_original(pred[0], values[did * 2]);
        values[did * 2 + 1] = transform.compute_original(pred[1], values[did * 2 + 1]);
    }
    Ok(())
}

/// Unify all decoded attributes (potentially with seams on secondary attributes) into a single
/// glTF-compatible `DracoMesh` (1 vertex index per corner across all attributes).
fn build_unified_mesh(
    base_ct: &CornerTable,
    seam_cts: &[CornerTable],
    decoders_meta: &[AttDecoderMeta],
    traversals: &[TraversalOrder],
    raw_attrs_per_decoder: Vec<Vec<crate::DracoAttribute>>,
) -> Result<DracoMesh, DracoError> {
    let num_corners = base_ct.num_corners();
    let num_decoders = decoders_meta.len();
    if num_decoders == 0 {
        return Ok(DracoMesh {
            num_points: base_ct.num_vertices as u32,
            indices: base_ct.corner_to_vertex.clone(),
            attributes: Vec::new(),
        });
    }

    // Fast path: check if ALL decoders have the exact same corner->vertex mapping as decoder 0!
    // (Always true for our own encoder and any mesh without attribute seams.)
    let all_same_topology = decoders_meta.iter().all(|dm| dm.att_data_id < 0)
        || decoders_meta.iter().all(|dm| {
            if dm.att_data_id < 0 {
                true
            } else {
                let sct = &seam_cts[dm.att_data_id as usize];
                sct.num_vertices == base_ct.num_vertices
                    && sct.corner_to_vertex == base_ct.corner_to_vertex
            }
        });

    if all_same_topology {
        // Map every corner directly to `traversals[0].vertex_to_data_id[base_ct.vertex(c)]`,
        // OR reorder any decoder d > 0 to match decoder 0's vertex numbering!
        let n_verts = base_ct.num_vertices;
        let trav0 = &traversals[0];
        let mut indices = vec![0u32; num_corners];
        for c in 0..num_corners {
            let v = base_ct.corner_to_vertex[c];
            indices[c] = trav0.vertex_to_data_id[v as usize];
        }

        let mut attributes = Vec::new();
        for (d_idx, attrs) in raw_attrs_per_decoder.into_iter().enumerate() {
            if d_idx == 0 {
                attributes.extend(attrs);
            } else {
                // Reorder decoder d_idx's attributes from trav[d_idx] order to trav0 order!
                let trav_d = &traversals[d_idx];
                // map[did0] = did_d for vertex `v = trav0.encoding_order[did0]`
                let mut map = vec![0usize; n_verts];
                for (did0, &v) in trav0.encoding_order.iter().enumerate() {
                    map[did0] = trav_d.vertex_to_data_id[v as usize] as usize;
                }
                for attr in attrs {
                    attributes.push(remap_attribute(&attr, &map));
                }
            }
        }

        return Ok(DracoMesh {
            num_points: n_verts as u32,
            indices,
            attributes,
        });
    }

    // General path (meshes with UV/normal seams where corner attributes split vertices):
    // Deduplicate unique corner tuples `(did_0, did_1, ..., did_{k-1})` in O(C)!
    use std::collections::HashMap;
    let mut tuple_to_point: HashMap<Vec<u32>, u32> = HashMap::with_capacity(base_ct.num_vertices * 2);
    let mut point_to_dids: Vec<Vec<usize>> = (0..num_decoders)
        .map(|_| Vec::with_capacity(base_ct.num_vertices))
        .collect();
    let mut indices = vec![0u32; num_corners];
    let mut key = vec![0u32; num_decoders];
    let mut num_points = 0u32;

    for c in 0..num_corners {
        for (d, dm) in decoders_meta.iter().enumerate() {
            let active_ct = if dm.att_data_id < 0 {
                base_ct
            } else {
                &seam_cts[dm.att_data_id as usize]
            };
            let v = active_ct.corner_to_vertex[c];
            key[d] = traversals[d].vertex_to_data_id[v as usize];
        }
        let pt = if let Some(&existing) = tuple_to_point.get(&key) {
            existing
        } else {
            let p = num_points;
            num_points += 1;
            tuple_to_point.insert(key.clone(), p);
            for d in 0..num_decoders {
                point_to_dids[d].push(key[d] as usize);
            }
            p
        };
        indices[c] = pt;
    }

    let mut attributes = Vec::new();
    for (d_idx, attrs) in raw_attrs_per_decoder.into_iter().enumerate() {
        for attr in attrs {
            attributes.push(remap_attribute(&attr, &point_to_dids[d_idx]));
        }
    }

    Ok(DracoMesh {
        num_points,
        indices,
        attributes,
    })
}

fn remap_attribute(attr: &crate::DracoAttribute, map: &[usize]) -> crate::DracoAttribute {
    let nc = usize::from(attr.num_components);
    let n = map.len();
    let data = match &attr.data {
        AttributeData::F32(src) => {
            let mut dst = vec![0.0f32; n * nc];
            for (i, &s) in map.iter().enumerate() {
                dst[i * nc..(i + 1) * nc].copy_from_slice(&src[s * nc..(s + 1) * nc]);
            }
            AttributeData::F32(dst)
        }
        AttributeData::U8(src) => {
            let mut dst = vec![0u8; n * nc];
            for (i, &s) in map.iter().enumerate() {
                dst[i * nc..(i + 1) * nc].copy_from_slice(&src[s * nc..(s + 1) * nc]);
            }
            AttributeData::U8(dst)
        }
        AttributeData::I8(src) => {
            let mut dst = vec![0i8; n * nc];
            for (i, &s) in map.iter().enumerate() {
                dst[i * nc..(i + 1) * nc].copy_from_slice(&src[s * nc..(s + 1) * nc]);
            }
            AttributeData::I8(dst)
        }
        AttributeData::U16(src) => {
            let mut dst = vec![0u16; n * nc];
            for (i, &s) in map.iter().enumerate() {
                dst[i * nc..(i + 1) * nc].copy_from_slice(&src[s * nc..(s + 1) * nc]);
            }
            AttributeData::U16(dst)
        }
        AttributeData::I16(src) => {
            let mut dst = vec![0i16; n * nc];
            for (i, &s) in map.iter().enumerate() {
                dst[i * nc..(i + 1) * nc].copy_from_slice(&src[s * nc..(s + 1) * nc]);
            }
            AttributeData::I16(dst)
        }
        AttributeData::U32(src) => {
            let mut dst = vec![0u32; n * nc];
            for (i, &s) in map.iter().enumerate() {
                dst[i * nc..(i + 1) * nc].copy_from_slice(&src[s * nc..(s + 1) * nc]);
            }
            AttributeData::U32(dst)
        }
        AttributeData::I32(src) => {
            let mut dst = vec![0i32; n * nc];
            for (i, &s) in map.iter().enumerate() {
                dst[i * nc..(i + 1) * nc].copy_from_slice(&src[s * nc..(s + 1) * nc]);
            }
            AttributeData::I32(dst)
        }
    };
    crate::DracoAttribute {
        attribute_type: attr.attribute_type,
        num_components: attr.num_components,
        normalized: attr.normalized,
        unique_id: attr.unique_id,
        data,
    }
}

#[allow(dead_code)]
fn _keep_rans_sym_import(_: Option<RAnsSymbolDecoder<'_>>) {}
