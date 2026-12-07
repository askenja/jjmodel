"""
Created on Mon Dec 7 2026
@author: a-vani
"""

"""Weighted photometry of unresolved, independently evolving pairs in SSP tables."""

import numpy as np


_COMPONENT_TYPES = ('MS', 'WD', 'RG', 'BD', 'Other')
BINARY_TYPES = tuple(f'{left}+{right}' for j, right in enumerate(_COMPONENT_TYPES)
                     for left in _COMPONENT_TYPES[:j + 1])


def _component_indices(phase):
    phase = np.ma.asarray(phase, dtype=float).filled(np.nan)
    return np.select([phase == 1, (phase == 10) | (phase == 11), phase == 3, phase == 20],
                     [0, 1, 2, 3], default=4)


def binary_type_indices(left_phase, right_phase):
    """Return indices into BINARY_TYPES for aligned present-day component phases.

    Padova phase 1 denotes main-sequence dwarfs and 3 the red giant branch.
    JJModel uses 10/11 for white dwarfs and 20 for brown dwarfs.
    Other includes remaining, missing and unrecognised phases.
    For readable pair tags, use np.asarray(BINARY_TYPES)[indices].
    """
    left, right = _component_indices(left_phase), _component_indices(right_phase)
    lo, hi = np.minimum(left, right), np.maximum(left, right)
    # The first hi rows of the triangular pair list contain 1 + ... + hi tags.
    return hi * (hi + 1) // 2 + lo


def cmd_sources(table, bands, weights, binary_fraction=0.0, binary_type=None, *, return_components=False):
    """Yield (magnitudes, source weights) for one component at one radius.

    Magnitudes have shape (number of bands, number of sources). Input weights
    count individual stars before any photometric selection. Pairing is
    independent within each exact (age, FeH) group. The binary fraction is
    the fraction of coeval systems that are pairs. Rows whose individual ages
    have been recalibrated away from age_ref remain single. No sampling is used.
    Set binary_type to select only that contribution to the full CMD. See
    BINARY_TYPES and binary_type_indices for the supported phase tags.
    With return_components=True, also yield (left, right) row indices.
    A single-source block has its row indices in left and right=None.
    With binary_type=None, pairs cover every eligible phase in the cohort.
    With a binary_type filter, row order follows the tag. Within a class the order is not by mass.
    """
    if binary_type is not None and binary_type not in BINARY_TYPES:
        raise ValueError(f"binary_type must be one of {BINARY_TYPES} or None")
    f = float(binary_fraction)
    if not 0 <= f <= 1:
        raise ValueError("binary_fraction must be between 0 and 1")

    mags = np.array([np.ma.asarray(table[band], dtype=float).filled(np.nan) for band in bands])
    weights = np.ma.asarray(weights, dtype=float).filled(np.nan)
    if weights.shape != (mags.shape[1],):
        raise ValueError("Provide one component weight per SSP row")
    if f == 0:
        if binary_type is None:
            yield (mags, weights, np.arange(weights.size), None) if return_components else (mags, weights)
        return

    if np.any(~np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("Binary pairing requires finite, nonnegative component weights")
    rows = np.flatnonzero(weights > 0)
    if not rows.size:
        return
    names = getattr(table, 'colnames', None)
    if names is None:
        names = table.keys() if hasattr(table, 'keys') else table.dtype.names
    age = np.ma.asarray(table['age'], dtype=float).filled(np.nan)[rows]
    feh = np.ma.asarray(table['FeH'], dtype=float).filled(np.nan)[rows]
    if not (np.all(np.isfinite(age)) and np.all(np.isfinite(feh))
            and np.all(np.isfinite(mags[:, rows]))):
        raise ValueError("Positive-weight components require finite age, FeH and magnitudes")
    if 'age_ref' in names:
        coeval = age == np.ma.asarray(table['age_ref'], dtype=float).filled(np.nan)[rows]
        if not np.all(coeval):
            # Individually re-aged remnants no longer belong to their original
            # isochrone. Retain their measured weight as individual sources.
            singles = rows[~coeval]
            if binary_type is None:
                block = mags[:, singles], weights[singles]
                yield (*block, singles, None) if return_components else block
            rows, age, feh = rows[coeval], age[coeval], feh[coeval]
            if not rows.size:
                return

    if binary_type is not None:
        component = _component_indices(table['phase'])
        left_type, right_type = (_COMPONENT_TYPES.index(tag) for tag in binary_type.split('+'))
    if f < 1 and binary_type is None:
        block = mags[:, rows], weights[rows] * ((1 - f) / (1 + f))
        yield (*block, rows, None) if return_components else block

    order = np.lexsort((feh, age))
    cuts = np.flatnonzero((np.diff(age[order]) != 0) | (np.diff(feh[order]) != 0)) + 1
    for group in np.split(rows[order], cuts):
        left = right = group
        orders = 1
        if binary_type is not None:
            left = group[component[group] == left_type]
            right = group[component[group] == right_type]
            # A mixed pair represents both orders in the full pair sum.
            orders = 1 if left_type == right_type else 2
        if not len(left) or not len(right):
            continue
        probabilities = weights[right] / weights[group].sum()
        block_size = max(1, 65536 // len(right))
        secondary = mags[:, None, right]
        for start in range(0, len(left), block_size):
            block = left[start:start + block_size]
            primary = mags[:, block, None]
            brighter = np.minimum(primary, secondary)
            flux_ratio = 10 ** (-0.4 * np.abs(primary - secondary))
            blended = brighter - (2.5 / np.log(10)) * np.log1p(flux_ratio)
            pair_weights = (orders * f / (1 + f)) * weights[block, None] * probabilities
            photometry = blended.reshape(len(bands), -1), pair_weights.ravel()
            if return_components:
                yield (*photometry, np.repeat(block, len(right)), np.tile(right, len(block)))
            else:
                yield photometry
