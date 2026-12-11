//! Conservative teacher feedback; never advances the live game or its RNG.
use crate::core::blind::execute_hand;
use crate::core::game::{DecisionError, DecisionPoint, Game};
use itertools::Itertools;

pub(crate) struct ScoredHand {
    pub(crate) targets: Vec<usize>,
    pub(crate) score: u64,
}

impl Game {
    /// Score every legal subset. An uncertain candidate makes the maximum
    /// uncertain too, so leave the whole question unlabelled in that case.
    pub(crate) fn certain_hand_scores(&self) -> Result<Option<Vec<ScoredHand>>, DecisionError> {
        if self.decision_point() != DecisionPoint::PlayingHand {
            return Err(DecisionError::InvalidPhase);
        }
        if self.concealed_scoring_inputs() {
            return Ok(None);
        }
        let mut scores = Vec::new();
        for size in 1..=5.min(self.hand.cards().len()) {
            for targets in (0..self.hand.cards().len()).combinations(size) {
                if let Some((score, certain)) = self.selection_score(&targets) {
                    if !certain {
                        return Ok(None);
                    }
                    scores.push(ScoredHand { targets, score });
                }
            }
        }
        Ok((!scores.is_empty()).then_some(scores))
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
        if self.decision_point() != DecisionPoint::PlayingHand {
            return Err(DecisionError::InvalidPhase);
        }
        if self.concealed_scoring_inputs() {
            return Ok(None);
        }
        for size in 1..=5.min(self.hand.cards().len()) {
            for indices in (0..self.hand.cards().len()).combinations(size) {
                // Random outcomes (including stochastic Joker effects) cannot
                // certify a win, even when this particular seed would succeed.
                if self
                    .selection_score(&indices)
                    .is_some_and(|(score, certain)| certain && score >= needed)
                {
                    return Ok(Some(indices));
                }
            }
        }
        Ok(None)
    }
}
