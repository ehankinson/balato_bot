/// Visit set-bit indices in ascending order.
pub(crate) fn indices(mut mask: u32) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let index = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        Some(index)
    })
}

/// A selection names distinct, existing occurrences, even when objects are identical.
pub(crate) fn valid_indices(indices: &[usize], length: usize) -> bool {
    indices
        .iter()
        .enumerate()
        .all(|(position, index)| *index < length && !indices[..position].contains(index))
}

/// Distinct, in-range positions as a bit mask; `None` when a position repeats or is out of range.
pub(crate) fn mask_from_indices(indices: &[usize], length: usize) -> Option<u32> {
    valid_indices(indices, length).then(|| {
        indices
            .iter()
            .fold(0u32, |mask, &index| mask | (1u32 << index))
    })
}

/// Each new slot receives the object at the specified old index.
pub(crate) fn valid_permutation(order: &[usize], length: usize) -> bool {
    order.len() == length && valid_indices(order, length)
}
