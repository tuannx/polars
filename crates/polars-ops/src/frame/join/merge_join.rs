use std::borrow::Cow;
use std::cmp::Ordering;
use std::iter::repeat_n;
use std::sync::Arc;

use bytemuck::TransparentWrapper;
use polars_arrow::array::Array;
use polars_arrow::array::builder::ShareStrategy;
use polars_core::frame::builder::DataFrameBuilder;
use polars_core::prelude::*;
use polars_core::with_match_physical_numeric_polars_type;
use polars_defs::join::{JoinArgs, JoinType};
use polars_utils::sort::reorder_cmp;
use polars_utils::total_ord::{TotalOrd, TotalOrdWrap};
use polars_utils::{IdxSize, format_pl_smallstr};

use crate::series::coalesce_columns;

#[allow(clippy::too_many_arguments)]
pub fn match_keys(
    build_keys: &Series,
    probe_keys: &Series,
    gather_build: &mut Vec<IdxSize>,
    gather_probe: &mut Vec<IdxSize>,
    gather_probe_unmatched: Option<&mut Vec<IdxSize>>,
    build_emit_unmatched: bool,
    descending: bool,
    nulls_last: bool,
    nulls_equal: bool,
    keys_row_encoded: bool,
    limit_results: usize,
    build_row_offset: &mut usize,
    probe_row_offset: &mut usize,
    probe_last_matched: &mut usize,
) {
    macro_rules! dispatch {
        ($build_keys_ca:expr) => {
            match_keys_impl(
                $build_keys_ca,
                probe_keys.as_ref().as_ref(),
                gather_build,
                gather_probe,
                gather_probe_unmatched,
                build_emit_unmatched,
                descending,
                nulls_last,
                nulls_equal,
                limit_results,
                build_row_offset,
                probe_row_offset,
                probe_last_matched,
            )
        };
    }

    assert_eq!(build_keys.dtype(), probe_keys.dtype());
    debug_assert!(!keys_row_encoded || matches!(build_keys.dtype(), DataType::BinaryOffset));
    match build_keys.dtype() {
        dt if dt.is_primitive_numeric() => {
            with_match_physical_numeric_polars_type!(dt, |$T| {
                type PhysCa = ChunkedArray<$T>;
                let build_keys_ca: &PhysCa  = build_keys.as_ref().as_ref();
                dispatch!(build_keys_ca)
            })
        },
        DataType::Boolean => dispatch!(build_keys.bool().unwrap()),
        DataType::String => dispatch!(build_keys.str().unwrap()),
        DataType::Binary => dispatch!(build_keys.binary().unwrap()),
        DataType::BinaryOffset => {
            if keys_row_encoded && !nulls_equal {
                match_row_encoded_keys_impl(
                    build_keys.binary_offset().unwrap(),
                    probe_keys.binary_offset().unwrap(),
                    gather_build,
                    gather_probe,
                    gather_probe_unmatched,
                    build_emit_unmatched,
                    descending,
                    limit_results,
                    build_row_offset,
                    probe_row_offset,
                    probe_last_matched,
                )
            } else {
                dispatch!(build_keys.binary_offset().unwrap())
            }
        },
        #[cfg(feature = "dtype-categorical")]
        DataType::Enum(cats, _) => with_match_categorical_physical_type!(cats.physical(), |$C| {
            type PhysCa = ChunkedArray<<$C as PolarsCategoricalType>::PolarsPhysical>;
            let build_keys_ca: &PhysCa = build_keys.as_ref().as_ref();
            dispatch!(build_keys_ca)
        }),
        DataType::Null => match_null_keys_impl(
            build_keys.len(),
            probe_keys.len(),
            gather_build,
            gather_probe,
            gather_probe_unmatched,
            build_emit_unmatched,
            descending,
            nulls_equal,
            limit_results,
            build_row_offset,
            probe_row_offset,
            probe_last_matched,
        ),
        dt => unimplemented!("merge-join kernel not implemented for {:?}", dt),
    }
}

#[allow(clippy::mut_range_bound, clippy::too_many_arguments)]
fn match_keys_loop<B>(
    build_len: usize,
    probe_len: usize,
    gather_build: &mut Vec<IdxSize>,
    gather_probe: &mut Vec<IdxSize>,
    mut gather_probe_unmatched: Option<&mut Vec<IdxSize>>,
    build_emit_unmatched: bool,
    limit_results: usize,
    build_row_offset: &mut usize,
    probe_row_offset: &mut usize,
    probe_first_unmatched: &mut usize,
    get_build: impl Fn(usize) -> Option<B>,
    cmp_probe: impl Fn(&B, usize) -> (Ordering, bool),
) {
    assert!(gather_build.is_empty());
    assert!(gather_probe.is_empty());

    while *build_row_offset < build_len {
        if gather_build.len() >= limit_results {
            return;
        }

        let mut build_keyval_matched = false;

        if let Some(build_keyval) = get_build(*build_row_offset) {
            for probe_idx in *probe_row_offset..probe_len {
                let (ord, probe_can_match) = cmp_probe(&build_keyval, probe_idx);

                match ord {
                    Ordering::Equal => {
                        if probe_can_match {
                            if let Some(probe_unmatched) = gather_probe_unmatched.as_mut() {
                                // All probe keys up to and *excluding* this matched key are unmatched
                                probe_unmatched.extend(
                                    *probe_first_unmatched as IdxSize..probe_idx as IdxSize,
                                );
                                *probe_first_unmatched =
                                    (*probe_first_unmatched).max(probe_idx + 1);
                            }
                            gather_build.push(*build_row_offset as IdxSize);
                            gather_probe.push(probe_idx as IdxSize);
                            build_keyval_matched = true;
                        }
                    },
                    Ordering::Greater => {
                        if let Some(probe_unmatched) = gather_probe_unmatched.as_mut() {
                            // All probe keys up to and *including* this matched key are unmatched
                            probe_unmatched
                                .extend(*probe_first_unmatched as IdxSize..=probe_idx as IdxSize);
                            *probe_first_unmatched = (*probe_first_unmatched).max(probe_idx + 1);
                        }
                        *probe_row_offset = probe_idx + 1;
                    },
                    Ordering::Less => {
                        break;
                    },
                }
            }
        }
        if build_emit_unmatched && !build_keyval_matched {
            gather_build.push(*build_row_offset as IdxSize);
            gather_probe.push(IdxSize::MAX);
        }
        *build_row_offset += 1;
    }
    if let Some(probe_unmatched) = gather_probe_unmatched {
        probe_unmatched.extend(*probe_first_unmatched as IdxSize..probe_len as IdxSize);
        *probe_first_unmatched = probe_len;
    }
    *probe_row_offset = probe_len;
}

#[allow(clippy::too_many_arguments)]
fn match_keys_impl<'a, T: PolarsDataType>(
    build_keys: &'a ChunkedArray<T>,
    probe_keys: &'a ChunkedArray<T>,
    gather_build: &mut Vec<IdxSize>,
    gather_probe: &mut Vec<IdxSize>,
    gather_probe_unmatched: Option<&mut Vec<IdxSize>>,
    build_emit_unmatched: bool,
    descending: bool,
    nulls_last: bool,
    nulls_equal: bool,
    limit_results: usize,
    build_row_offset: &mut usize,
    probe_row_offset: &mut usize,
    probe_first_unmatched: &mut usize,
) where
    T::Physical<'a>: TotalOrd,
{
    let build_key = build_keys.downcast_as_array();
    let probe_key = probe_keys.downcast_as_array();

    match_keys_loop(
        build_key.len(),
        probe_key.len(),
        gather_build,
        gather_probe,
        gather_probe_unmatched,
        build_emit_unmatched,
        limit_results,
        build_row_offset,
        probe_row_offset,
        probe_first_unmatched,
        |build_idx| {
            let build_keyval = unsafe { build_key.get_unchecked(build_idx) };
            (nulls_equal || build_keyval.is_some()).then_some(build_keyval)
        },
        |build_keyval, probe_idx| {
            let probe_keyval = unsafe { probe_key.get_unchecked(probe_idx) };
            let ord = reorder_cmp(
                TotalOrdWrap::wrap_ref(build_keyval),
                TotalOrdWrap::wrap_ref(&probe_keyval),
                descending,
                nulls_last,
            );
            // When `!nulls_equal`, `build_keyval` is `Some`, so `None` probe keys never compare `Equal`.
            (ord, true)
        },
    );
}

/// Matches multi-column row-encoded keys with `nulls_equal = false`.
///
/// Row-encoded keys are marked null wherever any key column is null, while their
/// underlying bytes remain sorted in key order. Comparing bytes past validity
/// advances past or breaks at null runs in linear time.
#[allow(clippy::too_many_arguments)]
fn match_row_encoded_keys_impl(
    build_keys: &BinaryOffsetChunked,
    probe_keys: &BinaryOffsetChunked,
    gather_build: &mut Vec<IdxSize>,
    gather_probe: &mut Vec<IdxSize>,
    gather_probe_unmatched: Option<&mut Vec<IdxSize>>,
    build_emit_unmatched: bool,
    descending: bool,
    limit_results: usize,
    build_row_offset: &mut usize,
    probe_row_offset: &mut usize,
    probe_first_unmatched: &mut usize,
) {
    let build_key = build_keys.downcast_as_array();
    let probe_key = probe_keys.downcast_as_array();

    match_keys_loop(
        build_key.len(),
        probe_key.len(),
        gather_build,
        gather_probe,
        gather_probe_unmatched,
        build_emit_unmatched,
        limit_results,
        build_row_offset,
        probe_row_offset,
        probe_first_unmatched,
        |build_idx| unsafe { build_key.get_unchecked(build_idx) },
        |build_bytes, probe_idx| {
            let probe_bytes = unsafe { probe_key.value_unchecked(probe_idx) };
            let mut ord = build_bytes.cmp(&probe_bytes);
            if descending {
                ord = ord.reverse();
            }
            let probe_can_match = ord.is_eq() && !unsafe { probe_key.is_null_unchecked(probe_idx) };
            (ord, probe_can_match)
        },
    );
}

#[allow(clippy::mut_range_bound, clippy::too_many_arguments)]
fn match_null_keys_impl(
    build_n: usize,
    probe_n: usize,
    gather_build: &mut Vec<IdxSize>,
    gather_probe: &mut Vec<IdxSize>,
    gather_probe_unmatched: Option<&mut Vec<IdxSize>>,
    build_emit_unmatched: bool,
    _descending: bool,
    nulls_equal: bool,
    limit_results: usize,
    build_row_offset: &mut usize,
    probe_row_offset: &mut usize,
    probe_last_matched: &mut usize,
) {
    assert!(gather_build.is_empty());
    assert!(gather_probe.is_empty());

    if nulls_equal {
        // All keys will match all other keys, so just emit the Cartesian product
        while *build_row_offset < build_n {
            if gather_build.len() >= limit_results {
                return;
            }
            for probe_idx in *probe_row_offset..probe_n {
                gather_build.push(*build_row_offset as IdxSize);
                gather_probe.push(probe_idx as IdxSize);
            }
            *build_row_offset += 1;
        }
    } else {
        // No keys can ever match, so just emit all build keys into gather_build
        // and all probe keys into gather_probe_unmatched.
        if build_emit_unmatched {
            gather_build.extend(0..build_n as IdxSize);
            gather_probe.extend(repeat_n(IdxSize::MAX, build_n));
        }
        if let Some(probe_unmatched) = gather_probe_unmatched {
            probe_unmatched.extend(*probe_last_matched as IdxSize..probe_n as IdxSize);
            *probe_last_matched = probe_n;
        }
    }
    *build_row_offset = build_n;
    *probe_row_offset = probe_n;
}

#[derive(Debug)]
struct MergeJoinSideProjection {
    indices: Vec<usize>,
    schema: Arc<Schema>,
    gather_nulls: bool,
}

impl MergeJoinSideProjection {
    fn new(input: &Schema, indices: Vec<usize>, gather_nulls: bool) -> Self {
        let schema = indices
            .iter()
            .map(|&idx| {
                let (name, dtype) = input.get_at_index(idx).unwrap();
                (name.clone(), dtype.clone())
            })
            .collect();
        Self {
            indices,
            schema: Arc::new(schema),
            gather_nulls,
        }
    }

    fn select<'a>(&self, df: &'a DataFrame) -> Cow<'a, DataFrame> {
        if self.indices.len() == df.width() {
            return Cow::Borrowed(df);
        }
        let columns = self
            .indices
            .iter()
            .map(|&i| df.columns()[i].clone())
            .collect();
        // SAFETY: The projection preserves column lengths, names, and types.
        Cow::Owned(unsafe { DataFrame::new_unchecked(df.height(), columns) })
    }

    // The projected frame, builder, and indices must satisfy the corresponding
    // side of MergeJoinProjection::gather_and_postprocess's contract.
    unsafe fn gather(
        &self,
        df: &DataFrame,
        indices: Option<&[IdxSize]>,
        height: usize,
        builder: &mut DataFrameBuilder,
    ) -> DataFrame {
        match indices {
            Some(indices) if self.gather_nulls => {
                builder.opt_gather_extend(df, indices, ShareStrategy::Never);
                builder.freeze_reset()
            },
            Some(indices) => {
                // SAFETY: The matcher emits only in-bounds indices on this side.
                unsafe { builder.gather_extend(df, indices, ShareStrategy::Never) };
                builder.freeze_reset()
            },
            None => DataFrame::full_null(&self.schema, height),
        }
    }
}

#[derive(Debug)]
pub struct MergeJoinProjection {
    left: MergeJoinSideProjection,
    right: MergeJoinSideProjection,
    coalesced_keys: Vec<(usize, usize)>,
    // Right gather columns with no output name contribute only to a coalesced left key.
    right_output_names: Vec<Option<PlSmallStr>>,
}

impl MergeJoinProjection {
    pub fn new(
        left: &Schema,
        right: &Schema,
        output: &Schema,
        pre_drop: &Schema,
        args: &JoinArgs,
        left_on: &[PlSmallStr],
        right_on: &[PlSmallStr],
    ) -> Self {
        let should_coalesce = args.should_coalesce();
        let left_keys_coalesced_away = should_coalesce && matches!(args.how, JoinType::Right);
        let right_keys_coalesced_away = should_coalesce && !left_keys_coalesced_away;
        let coalesce_full = should_coalesce && matches!(args.how, JoinType::Full);
        let left_keys: PlHashSet<_> = left_on.iter().collect();
        let right_keys: PlHashSet<_> = right_on.iter().collect();
        let coalesced_keys: Vec<_> = if coalesce_full {
            left_on
                .iter()
                .zip(right_on)
                .filter(|(l, _)| output.contains(l))
                .collect()
        } else {
            Vec::new()
        };
        let needed_right_keys: PlHashSet<_> = coalesced_keys.iter().map(|&(_, r)| r).collect();

        let left_indices = left
            .iter_names()
            .enumerate()
            .filter(|(_, col)| {
                output.contains(col) && !(left_keys_coalesced_away && left_keys.contains(col))
            })
            .map(|(idx, _)| idx)
            .collect();

        let mut right_indices = Vec::new();
        let mut right_output_names = Vec::new();
        for (idx, col) in right.iter_names().enumerate() {
            if right_keys_coalesced_away && right_keys.contains(col) {
                if needed_right_keys.contains(col) {
                    right_indices.push(idx);
                    right_output_names.push(None);
                }
                continue;
            }

            // Resolve suffixes before pruning the left namesake from the gather.
            let collides = pre_drop.contains(col)
                && left.contains(col)
                && !(left_keys_coalesced_away && left_keys.contains(col));
            let name = if collides {
                format_pl_smallstr!("{col}{}", args.suffix())
            } else {
                col.clone()
            };
            if output.contains(&name) {
                right_indices.push(idx);
                right_output_names.push(Some(name));
            }
        }

        let left = MergeJoinSideProjection::new(
            left,
            left_indices,
            matches!(args.how, JoinType::Right | JoinType::Full),
        );
        let right = MergeJoinSideProjection::new(
            right,
            right_indices,
            matches!(args.how, JoinType::Left | JoinType::Full),
        );
        let coalesced_keys = coalesced_keys
            .into_iter()
            .map(|(l, r)| {
                (
                    left.schema.index_of(l).unwrap(),
                    right.schema.index_of(r).unwrap(),
                )
            })
            .collect();

        Self {
            left,
            right,
            coalesced_keys,
            right_output_names,
        }
    }

    pub fn select<'a>(
        &self,
        build: &'a DataFrame,
        probe: &'a DataFrame,
        left_is_build: bool,
    ) -> (Cow<'a, DataFrame>, Cow<'a, DataFrame>) {
        if left_is_build {
            (self.left.select(build), self.right.select(probe))
        } else {
            (self.right.select(build), self.left.select(probe))
        }
    }

    /// Gather output rows from the projected sides and coalesce keys.
    ///
    /// # Safety
    /// - `build` and `probe` must be rechunked frames projected by `self.select`
    ///   for this projection's input schemas and the same `left_is_build`.
    /// - At least one gather slice must be present, and two present slices must
    ///   have the same length. Every index must be in bounds of its frame.
    ///   `IdxSize::MAX` is allowed on a side only if the opposite join side
    ///   emits unmatched rows. An absent slice supplies an all-null side.
    /// - `df_builders` must be `None` or the unmodified, reset builders populated
    ///   by a previous call using this projection.
    pub unsafe fn gather_and_postprocess(
        &self,
        build: &DataFrame,
        probe: &DataFrame,
        gather_build: Option<&[IdxSize]>,
        gather_probe: Option<&[IdxSize]>,
        df_builders: &mut Option<(DataFrameBuilder, DataFrameBuilder)>,
        left_is_build: bool,
    ) -> PolarsResult<DataFrame> {
        let ((left, gather_left), (right, gather_right)) = if left_is_build {
            ((build, gather_build), (probe, gather_probe))
        } else {
            ((probe, gather_probe), (build, gather_build))
        };
        let height = gather_left.or(gather_right).unwrap().len();
        let (left_builder, right_builder) = df_builders.get_or_insert_with(|| {
            (
                DataFrameBuilder::new(self.left.schema.clone()),
                DataFrameBuilder::new(self.right.schema.clone()),
            )
        });
        // SAFETY: The caller guarantees the schema, builder state, and indices on both sides.
        let (mut left, right) = unsafe {
            (
                self.left
                    .gather(left, gather_left, height, left_builder)
                    .into_columns(),
                self.right
                    .gather(right, gather_right, height, right_builder)
                    .into_columns(),
            )
        };

        // Keep right key columns available until every left key has consumed its
        // partners, including repeated right keys. Repeated left keys coalesce in
        // the order of the join condition.
        for &(l, r) in &self.coalesced_keys {
            left[l] = coalesce_columns(&[left[l].clone(), right[r].clone()])?;
        }
        left.extend(right.into_iter().zip(&self.right_output_names).filter_map(
            |(mut col, name)| {
                let name = name.as_ref()?;
                if col.name() != name {
                    col.rename(name.clone());
                }
                Some(col)
            },
        ));
        DataFrame::new(height, left)
    }
}

#[cfg(test)]
mod tests {
    use polars_core::df;
    use polars_defs::join::JoinCoalesce;

    use super::*;

    #[test]
    fn merge_join_projection_coalesces_repeated_keys() {
        let left = df!("a" => [] as [i32; 0], "b" => [] as [i32; 0]).unwrap();
        let right = df!("x" => [7, 10], "y" => [8, 11]).unwrap();
        let mut args = JoinArgs::new(JoinType::Full);
        args.coalesce = JoinCoalesce::CoalesceColumns;
        let projection = MergeJoinProjection::new(
            left.schema(),
            right.schema(),
            left.schema(),
            left.schema(),
            &args,
            &["a".into(), "a".into(), "b".into()],
            &["x".into(), "y".into(), "x".into()],
        );
        let (build, probe) = projection.select(&left, &right, true);
        // SAFETY: Both frames are projected single-chunk frames, [0, 1] are in
        // bounds of the right frame, and no builders have been used yet.
        let result = unsafe {
            projection.gather_and_postprocess(&build, &probe, None, Some(&[0, 1]), &mut None, true)
        }
        .unwrap();

        assert_eq!(result, df!("a" => [7, 10], "b" => [7, 10]).unwrap());
    }

    struct MatchKeysOpts {
        build_emit_unmatched: bool,
        probe_emit_unmatched: bool,
        descending: bool,
        nulls_last: bool,
        nulls_equal: bool,
        keys_row_encoded: bool,
        limit_results: usize,
    }

    fn run_match_keys_all(
        build_keys: &Series,
        probe_keys: &Series,
        opts: MatchKeysOpts,
    ) -> (Vec<(IdxSize, IdxSize)>, Vec<IdxSize>) {
        let mut all_pairs = Vec::new();
        let mut gather_build = Vec::new();
        let mut gather_probe = Vec::new();
        let mut probe_unmatched = Vec::new();
        let mut build_row_offset = 0;
        let mut probe_row_offset = 0;
        let mut probe_last_matched = 0;

        while build_row_offset < build_keys.len() || probe_row_offset < probe_keys.len() {
            gather_build.clear();
            gather_probe.clear();
            match_keys(
                build_keys,
                probe_keys,
                &mut gather_build,
                &mut gather_probe,
                opts.probe_emit_unmatched.then_some(&mut probe_unmatched),
                opts.build_emit_unmatched,
                opts.descending,
                opts.nulls_last,
                opts.nulls_equal,
                opts.keys_row_encoded,
                opts.limit_results,
                &mut build_row_offset,
                &mut probe_row_offset,
                &mut probe_last_matched,
            );
            all_pairs.extend(
                gather_build
                    .iter()
                    .copied()
                    .zip(gather_probe.iter().copied()),
            );
        }

        (all_pairs, probe_unmatched)
    }

    fn reference_match_keys<K>(
        build: &[K],
        probe: &[K],
        keys_match: impl Fn(&K, &K) -> bool,
        build_emit_unmatched: bool,
        probe_emit_unmatched: bool,
    ) -> (Vec<(IdxSize, IdxSize)>, Vec<IdxSize>) {
        let mut pairs = Vec::new();
        let mut probe_matched = vec![false; probe.len()];
        for (bi, b) in build.iter().enumerate() {
            let mut matched = false;
            for (pi, p) in probe.iter().enumerate() {
                if keys_match(b, p) {
                    pairs.push((bi as IdxSize, pi as IdxSize));
                    probe_matched[pi] = true;
                    matched = true;
                }
            }
            if build_emit_unmatched && !matched {
                pairs.push((bi as IdxSize, IdxSize::MAX));
            }
        }
        let unmatched_probe = if probe_emit_unmatched {
            probe_matched
                .iter()
                .enumerate()
                .filter_map(|(pi, &m)| (!m).then_some(pi as IdxSize))
                .collect()
        } else {
            Vec::new()
        };
        (pairs, unmatched_probe)
    }

    #[test]
    fn match_keys_single_col_matches_reference() {
        type KeySlice<'a> = &'a [Option<i64>];
        let cases: &[(KeySlice<'_>, KeySlice<'_>)] = &[
            (
                &[None, None, Some(-2), Some(0), Some(0), Some(2), Some(5)],
                &[None, Some(-3), Some(-2), Some(0), Some(1), Some(2), Some(2)],
            ),
            (
                &[Some(0), Some(1), Some(2), None],
                &[Some(-2), Some(-1), None, None, None],
            ),
            (&[None, None], &[None, None, None]),
            (&[None, None], &[Some(1), Some(2)]),
            (&[Some(1), Some(2)], &[None, None]),
            (&[], &[None, Some(1)]),
            (&[None, Some(1)], &[]),
        ];

        for &(raw_build, raw_probe) in cases {
            for descending in [false, true] {
                for nulls_last in [false, true] {
                    let mut build = raw_build.to_vec();
                    let mut probe = raw_probe.to_vec();
                    build.sort_by(|a, b| {
                        reorder_cmp(
                            TotalOrdWrap::wrap_ref(a),
                            TotalOrdWrap::wrap_ref(b),
                            descending,
                            nulls_last,
                        )
                    });
                    probe.sort_by(|a, b| {
                        reorder_cmp(
                            TotalOrdWrap::wrap_ref(a),
                            TotalOrdWrap::wrap_ref(b),
                            descending,
                            nulls_last,
                        )
                    });
                    let build_s = Series::new("k".into(), &build);
                    let probe_s = Series::new("k".into(), &probe);

                    for nulls_equal in [false, true] {
                        for build_emit_unmatched in [false, true] {
                            for probe_emit_unmatched in [false, true] {
                                let expected = reference_match_keys(
                                    &build,
                                    &probe,
                                    |b, p| b == p && (nulls_equal || b.is_some()),
                                    build_emit_unmatched,
                                    probe_emit_unmatched,
                                );
                                for limit in [1, 3, 100] {
                                    let actual = run_match_keys_all(
                                        &build_s,
                                        &probe_s,
                                        MatchKeysOpts {
                                            build_emit_unmatched,
                                            probe_emit_unmatched,
                                            descending,
                                            nulls_last,
                                            nulls_equal,
                                            keys_row_encoded: false,
                                            limit_results: limit,
                                        },
                                    );
                                    assert_eq!(
                                        actual, expected,
                                        "mismatch for desc={descending}, nulls_last={nulls_last}, \
                                         nulls_equal={nulls_equal}, build_unm={build_emit_unmatched}, \
                                         probe_unm={probe_emit_unmatched}, limit={limit}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn match_keys_row_encoded_multi_col_matches_reference() {
        use polars_core::chunked_array::ops::row_encode::_get_rows_encoded_ca;

        let raw_build: Vec<(Option<i64>, Option<i64>)> = vec![
            (None, None),
            (None, Some(1)),
            (Some(-1), None),
            (Some(0), None),
            (Some(0), Some(0)),
            (Some(0), Some(0)),
            (Some(1), Some(0)),
            (Some(1), None),
            (Some(2), Some(1)),
        ];
        let raw_probe: Vec<(Option<i64>, Option<i64>)> = vec![
            (None, None),
            (None, None),
            (None, Some(1)),
            (Some(-2), Some(0)),
            (Some(-1), None),
            (Some(-1), None),
            (Some(0), None),
            (Some(0), None),
            (Some(0), Some(0)),
            (Some(1), None),
            (Some(1), Some(0)),
            (Some(1), Some(0)),
            (Some(3), Some(0)),
        ];

        for desc_a in [false, true] {
            for desc_b in [false, true] {
                for nl_a in [false, true] {
                    for nl_b in [false, true] {
                        let cmp_pair =
                            |x: &(Option<i64>, Option<i64>), y: &(Option<i64>, Option<i64>)| {
                                reorder_cmp(
                                    TotalOrdWrap::wrap_ref(&x.0),
                                    TotalOrdWrap::wrap_ref(&y.0),
                                    desc_a,
                                    nl_a,
                                )
                                .then_with(|| {
                                    reorder_cmp(
                                        TotalOrdWrap::wrap_ref(&x.1),
                                        TotalOrdWrap::wrap_ref(&y.1),
                                        desc_b,
                                        nl_b,
                                    )
                                })
                            };
                        let mut build = raw_build.clone();
                        let mut probe = raw_probe.clone();
                        build.sort_by(cmp_pair);
                        probe.sort_by(cmp_pair);

                        let encode = |rows: &[(Option<i64>, Option<i64>)],
                                      propagate_nulls: bool| {
                            let a: Vec<_> = rows.iter().map(|r| r.0).collect();
                            let b: Vec<_> = rows.iter().map(|r| r.1).collect();
                            let cols = [Column::new("a".into(), a), Column::new("b".into(), b)];
                            _get_rows_encoded_ca(
                                "k".into(),
                                &cols,
                                &[desc_a, desc_b],
                                &[nl_a, nl_b],
                                propagate_nulls,
                            )
                            .unwrap()
                            .into_series()
                        };

                        for nulls_equal in [false, true] {
                            let build_s = encode(&build, !nulls_equal);
                            let probe_s = encode(&probe, !nulls_equal);
                            for build_emit_unmatched in [false, true] {
                                for probe_emit_unmatched in [false, true] {
                                    let expected = reference_match_keys(
                                        &build,
                                        &probe,
                                        |b, p| {
                                            b == p
                                                && (nulls_equal || (b.0.is_some() && b.1.is_some()))
                                        },
                                        build_emit_unmatched,
                                        probe_emit_unmatched,
                                    );
                                    for limit in [1, 3, 100] {
                                        let actual = run_match_keys_all(
                                            &build_s,
                                            &probe_s,
                                            MatchKeysOpts {
                                                build_emit_unmatched,
                                                probe_emit_unmatched,
                                                descending: false,
                                                nulls_last: nl_a,
                                                nulls_equal,
                                                keys_row_encoded: true,
                                                limit_results: limit,
                                            },
                                        );
                                        assert_eq!(
                                            actual, expected,
                                            "row-encoded mismatch for desc=({desc_a},{desc_b}), \
                                             nl=({nl_a},{nl_b}), nulls_equal={nulls_equal}, \
                                             build_unm={build_emit_unmatched}, \
                                             probe_unm={probe_emit_unmatched}, limit={limit}"
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn match_keys_null_run_linear_time() {
        use std::cell::Cell;

        use polars_core::chunked_array::ops::row_encode::_get_rows_encoded_ca;

        let n = 25_000usize;

        for descending in [false, true] {
            for nulls_last in [false, true] {
                let mut build: Vec<Option<i64>> = (0..n as i64).map(Some).collect();
                build.push(None);
                let mut probe: Vec<Option<i64>> = if descending {
                    vec![Some(n as i64 + 2), Some(n as i64 + 1)]
                } else {
                    vec![Some(-2), Some(-1)]
                };
                probe.extend(std::iter::repeat_n(None, n));

                let cmp = |a: &Option<i64>, b: &Option<i64>| {
                    reorder_cmp(
                        TotalOrdWrap::wrap_ref(a),
                        TotalOrdWrap::wrap_ref(b),
                        descending,
                        nulls_last,
                    )
                };
                build.sort_by(cmp);
                probe.sort_by(cmp);

                let build_s = Series::new("k".into(), &build);
                let probe_s = Series::new("k".into(), &probe);

                // Deterministic linear-work proof: count inner probe comparisons directly.
                let comparisons = Cell::new(0usize);
                let build_arr = build_s.i64().unwrap().downcast_as_array();
                let probe_arr = probe_s.i64().unwrap().downcast_as_array();
                let (mut gb, mut gp, mut pu) = (Vec::new(), Vec::new(), Vec::new());
                let (mut bo, mut po, mut pfu) = (0, 0, 0);
                match_keys_loop(
                    build_arr.len(),
                    probe_arr.len(),
                    &mut gb,
                    &mut gp,
                    Some(&mut pu),
                    false,
                    100_000,
                    &mut bo,
                    &mut po,
                    &mut pfu,
                    |build_idx| {
                        let build_keyval = unsafe { build_arr.get_unchecked(build_idx) };
                        build_keyval.is_some().then_some(build_keyval)
                    },
                    |build_keyval, probe_idx| {
                        comparisons.set(comparisons.get() + 1);
                        let probe_keyval = unsafe { probe_arr.get_unchecked(probe_idx) };
                        let ord = reorder_cmp(
                            TotalOrdWrap::wrap_ref(build_keyval),
                            TotalOrdWrap::wrap_ref(&probe_keyval),
                            descending,
                            nulls_last,
                        );
                        (ord, true)
                    },
                );
                assert!(gb.is_empty());
                assert_eq!(pu.len(), probe.len());
                assert!(
                    comparisons.get() <= build.len() + probe.len(),
                    "single-col null run exceeded linear comparisons (desc={descending}, nulls_last={nulls_last}): {} > {}",
                    comparisons.get(),
                    build.len() + probe.len()
                );

                let (pairs, unmatched) = run_match_keys_all(
                    &build_s,
                    &probe_s,
                    MatchKeysOpts {
                        build_emit_unmatched: false,
                        probe_emit_unmatched: true,
                        descending,
                        nulls_last,
                        nulls_equal: false,
                        keys_row_encoded: false,
                        limit_results: 100_000,
                    },
                );
                assert!(pairs.is_empty());
                assert_eq!(unmatched.len(), probe.len());
            }
        }

        // Multi-column row-encoded keys with trailing (None, None) and interleaved partial-null runs.
        for nulls_last in [false, true] {
            let mut ba: Vec<Option<i64>> = (0..n as i64).map(Some).collect();
            ba.push(None);
            let mut bb: Vec<Option<i64>> = vec![Some(0); n];
            bb.push(None);

            // Interleaved partial nulls (-1, None) * (n/2) plus (None, None) * (n/2)
            let mut pa: Vec<Option<i64>> = vec![Some(-2)];
            pa.extend(std::iter::repeat_n(Some(-1), n / 2));
            pa.extend(std::iter::repeat_n(None, n / 2));
            let mut pb: Vec<Option<i64>> = vec![Some(0)];
            pb.extend(std::iter::repeat_n(None, n));

            let sort_pairs = |a: Vec<Option<i64>>, b: Vec<Option<i64>>| {
                let mut pairs: Vec<_> = a.into_iter().zip(b).collect();
                pairs.sort_by(|x, y| {
                    reorder_cmp(
                        TotalOrdWrap::wrap_ref(&x.0),
                        TotalOrdWrap::wrap_ref(&y.0),
                        false,
                        nulls_last,
                    )
                    .then_with(|| {
                        reorder_cmp(
                            TotalOrdWrap::wrap_ref(&x.1),
                            TotalOrdWrap::wrap_ref(&y.1),
                            false,
                            nulls_last,
                        )
                    })
                });
                let (sa, sb): (Vec<_>, Vec<_>) = pairs.into_iter().unzip();
                let cols = [Column::new("a".into(), sa), Column::new("b".into(), sb)];
                _get_rows_encoded_ca(
                    "k".into(),
                    &cols,
                    &[false, false],
                    &[nulls_last, nulls_last],
                    true,
                )
                .unwrap()
                .into_series()
            };

            let build_s = sort_pairs(ba, bb);
            let probe_s = sort_pairs(pa, pb);

            let comparisons = Cell::new(0usize);
            let build_arr = build_s.binary_offset().unwrap().downcast_as_array();
            let probe_arr = probe_s.binary_offset().unwrap().downcast_as_array();
            let (mut gb, mut gp, mut pu) = (Vec::new(), Vec::new(), Vec::new());
            let (mut bo, mut po, mut pfu) = (0, 0, 0);
            match_keys_loop(
                build_arr.len(),
                probe_arr.len(),
                &mut gb,
                &mut gp,
                Some(&mut pu),
                false,
                100_000,
                &mut bo,
                &mut po,
                &mut pfu,
                |build_idx| unsafe { build_arr.get_unchecked(build_idx) },
                |build_bytes, probe_idx| {
                    comparisons.set(comparisons.get() + 1);
                    let probe_bytes = unsafe { probe_arr.value_unchecked(probe_idx) };
                    let ord = build_bytes.cmp(&probe_bytes);
                    let probe_can_match =
                        ord.is_eq() && !unsafe { probe_arr.is_null_unchecked(probe_idx) };
                    (ord, probe_can_match)
                },
            );
            assert!(gb.is_empty());
            assert_eq!(pu.len(), probe_s.len());
            assert!(
                comparisons.get() <= build_s.len() + probe_s.len(),
                "multi-col row-encoded null run exceeded linear comparisons (nulls_last={nulls_last}): {} > {}",
                comparisons.get(),
                build_s.len() + probe_s.len()
            );

            let (pairs, unmatched) = run_match_keys_all(
                &build_s,
                &probe_s,
                MatchKeysOpts {
                    build_emit_unmatched: false,
                    probe_emit_unmatched: true,
                    descending: false,
                    nulls_last,
                    nulls_equal: false,
                    keys_row_encoded: true,
                    limit_results: 100_000,
                },
            );
            assert!(pairs.is_empty());
            assert_eq!(unmatched.len(), probe_s.len());
        }
    }
}
