//! Conservative teacher feedback; never advances the live game or its RNG.
use crate::core::blind::execute_hand;
use crate::core::game::{DecisionError, DecisionPoint, Game};
use itertools::Itertools;

pub(crate) struct ScoredHand {
    pub(crate) targets: Vec<usize>,
    pub(crate) score: u64,
}

impl Game {
    /// Visit every legal subset score in the same size/lexicographic order as
    /// `certain_hand_scores`. Returning `false` from `visit` stops the search.
    /// Concealed inputs yield no certified scores.
    fn for_each_legal_subset(
        &self,
        mut visit: impl FnMut(Vec<usize>, u64, bool) -> bool,
    ) -> Result<(), DecisionError> {
        if self.decision_point() != DecisionPoint::PlayingHand {
            return Err(DecisionError::InvalidPhase);
        }
        if self.concealed_scoring_inputs() {
            return Ok(());
        }
        for size in 1..=5.min(self.hand.cards().len()) {
            for targets in (0..self.hand.cards().len()).combinations(size) {
                if let Some((score, certain)) = self.selection_score(&targets) {
                    if !visit(targets, score, certain) {
                        return Ok(());
                    }
                }
            }
        }
        Ok(())
    }

    /// Score every legal subset. An uncertain candidate makes the maximum
    /// uncertain too, so leave the whole question unlabelled in that case.
    pub(crate) fn certain_hand_scores(&self) -> Result<Option<Vec<ScoredHand>>, DecisionError> {
        let mut scores = Vec::new();
        let mut all_certain = true;
        self.for_each_legal_subset(|targets, score, certain| {
            if !certain {
                all_certain = false;
                return false;
            }
            scores.push(ScoredHand { targets, score });
            true
        })?;
        Ok((all_certain && !scores.is_empty()).then_some(scores))
    }

    fn concealed_scoring_inputs(&self) -> bool {
        self.hand.cards().iter().any(|card| card.is_face_down())
            || self
                .state
                .jokers
                .as_slice()
                .iter()
                .any(|joker| joker.is_face_down())
    }

    fn selection_score(&self, targets: &[usize]) -> Option<(u64, bool)> {
        let mut state = self.state.clone();
        let mut hand = self.hand.clone();
        let result = execute_hand(&mut state, &mut hand, targets, &mut Vec::new())?;
        Some((result.score.max(0.0) as u64, state.rng == self.state.rng))
    }

    /// Certify a winning legal card subset in the current hand/Joker order.
    /// Concealed inputs and any RNG-consuming scoring path are left unlabelled.
    pub(crate) fn has_certain_winning_hand(&self) -> Result<bool, DecisionError> {
        self.certain_winning_hand().map(|indices| indices.is_some())
    }

    pub(crate) fn certain_winning_hand(&self) -> Result<Option<Vec<usize>>, DecisionError> {
        self.certain_hand_reaching_score(self.remaining_blind_score())
    }

    /// Certify at least 75% of the remaining target, rounded up to whole chips.
    pub(crate) fn has_certain_strong_hand(&self) -> Result<bool, DecisionError> {
        let needed = self.remaining_blind_score();
        let threshold = (u128::from(needed) * 3).div_ceil(4) as u64;
        self.certain_hand_reaching_score(threshold)
            .map(|hand| hand.is_some())
    }

    fn remaining_blind_score(&self) -> u64 {
        self.state
            .blind
            .score_requirement
            .saturating_sub(self.state.blind.chips_scored)
    }

    fn certain_hand_reaching_score(
        &self,
        needed: u64,
    ) -> Result<Option<Vec<usize>>, DecisionError> {
        let mut found = None;
        self.for_each_legal_subset(|indices, score, certain| {
            // Random outcomes (including stochastic Joker effects) cannot
            // certify a win, even when this particular seed would succeed.
            if certain && score >= needed {
                found = Some(indices);
                false
            } else {
                true
            }
        })?;
        Ok(found)
    }

    /// Whether every certified winning subset uses at least one discarded
    /// index, and at least one certified win exists. Invalid discard targets
    /// report false so callers can still let the ordinary action reject them.
    pub(crate) fn discard_breaks_win(&self, targets: &[usize]) -> Result<bool, DecisionError> {
        if targets.is_empty()
            || targets.len() > 5
            || !crate::core::selection::valid_indices(targets, self.hand.cards().len())
        {
            return Ok(false);
        }
        let needed = self.remaining_blind_score();
        let mut has_winner = false;
        let mut destroys_all = true;
        self.for_each_legal_subset(|indices, score, certain| {
            if certain && score >= needed {
                has_winner = true;
                if !indices.iter().any(|index| targets.contains(index)) {
                    destroys_all = false;
                    return false;
                }
            }
            true
        })?;
        Ok(has_winner && destroys_all)
    }
}
