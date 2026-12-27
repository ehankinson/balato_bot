use super::*;
use crate::core::enums::{Rank, Suit};
use crate::core::joker_types::JokerKind;

fn king_game(seed: u64, enhancement: Enhancement) -> Game {
    let mut game = Game::new(seed);
    game.apply_action(GameAction::SelectBlind(BlindKind::Small))
        .unwrap();
    game.hand = Hand::new();
    game.hand.add_card(Card::new(
        Rank::King,
        Suit::Clubs,
        enhancement,
        Edition::None,
        Seal::None,
    ));
    game
}

#[test]
fn certainty_uses_remaining_target_and_does_not_mutate_any_live_state() {
    let mut game = king_game(901, Enhancement::None);
    game.state.blind.score_requirement = 16;
    assert!(!game.has_certain_winning_hand().unwrap());
    game.state.blind.chips_scored = 1;
    let before = game.observe().unwrap();
    let rng = game.state.clone().rng;
    for _ in 0..3 {
        assert!(game.has_certain_winning_hand().unwrap());
        assert_eq!(game.observe().unwrap(), before);
        assert!(game.state.rng == rng);
    }
    game.apply_action(GameAction::PlayCards(vec![0])).unwrap();
    assert_eq!(game.state.blind.chips_scored, 16);
}

#[test]
fn strong_hand_uses_remaining_target_inclusive_boundary_and_rounds_up() {
    let mut game = king_game(975, Enhancement::None); // High card scores 15.
    game.state.blind.score_requirement = 120;
    game.state.blind.chips_scored = 100;
    let before = game.observe().unwrap();
    let rng = game.state.clone().rng;
    assert!(game.has_certain_strong_hand().unwrap());
    assert!(!game.has_certain_winning_hand().unwrap());
    assert_eq!(game.observe().unwrap(), before);
    assert!(game.state.rng == rng);
    game.state.blind.score_requirement = 121;
    assert!(!game.has_certain_strong_hand().unwrap());
    game.state.blind.score_requirement = u64::MAX;
    assert!(!game.has_certain_strong_hand().unwrap());
}

#[test]
fn strong_hand_respects_debuffs_hidden_inputs_randomness_and_phase() {
    let mut game = king_game(976, Enhancement::None);
    game.state.blind.score_requirement = 20;
    assert!(game.has_certain_strong_hand().unwrap());
    game.state.blind.kind = BlindKind::Boss(BossBlinds::Club);
    assert!(!game.has_certain_strong_hand().unwrap());
    game.state.blind.boss_ability_disabled = true;
    assert!(game.has_certain_strong_hand().unwrap());
    game.hand.cards_mut()[0].set_face_down(true);
    assert!(!game.has_certain_strong_hand().unwrap());
    let mut lucky = king_game(977, Enhancement::Lucky);
    lucky.state.blind.score_requirement = 20;
    assert!(!lucky.has_certain_strong_hand().unwrap());
    assert!(Game::new(978).has_certain_strong_hand().is_err());
}

#[test]
fn deterministic_jokers_upgrades_and_boss_debuffs_use_the_actual_scorer() {
    let mut game = king_game(902, Enhancement::None);
    game.state.jokers.add(Joker::create_joker(JokerKind::Joker));
    game.state.blind.score_requirement = 75;
    assert!(game.has_certain_winning_hand().unwrap());
    game.state.blind.kind = BlindKind::Boss(BossBlinds::Club);
    assert!(!game.has_certain_winning_hand().unwrap());
    game.state.blind.boss_ability_disabled = true;
    assert!(game.has_certain_winning_hand().unwrap());
    game.state.hand_scores[0].mult = 10;
    game.state.blind.score_requirement = 210;
    assert!(game.has_certain_winning_hand().unwrap());
}

#[test]
fn random_lucky_wins_are_never_certified_and_glass_scoring_can_be() {
    let mut lucky_was_seen = false;
    for seed in 903..963 {
        let mut game = king_game(seed, Enhancement::Lucky);
        game.state.blind.score_requirement = 100;
        assert!(!game.has_certain_winning_hand().unwrap());
        let score = game.state.play_hand(&mut game.hand, vec![0]).unwrap();
        lucky_was_seen |= score.score >= 100.0;
    }
    assert!(lucky_was_seen);
    let mut game = king_game(963, Enhancement::Glass);
    game.state.blind.score_requirement = 30;
    assert!(game.has_certain_winning_hand().unwrap());
}

#[test]
fn concealed_cards_and_jokers_do_not_supply_teacher_information() {
    let mut game = king_game(964, Enhancement::None);
    game.state.blind.score_requirement = 1;
    game.hand.cards_mut()[0].set_face_down(true);
    assert!(!game.has_certain_winning_hand().unwrap());
    game.hand.cards_mut()[0].set_face_down(false);
    let mut joker = Joker::create_joker(JokerKind::Joker);
    joker.set_face_down(true);
    game.state.jokers.add(joker);
    assert!(!game.has_certain_winning_hand().unwrap());
}

#[test]
fn illegal_psychic_hands_and_nonplaying_queries_are_rejected() {
    let mut game = king_game(965, Enhancement::None);
    game.state.blind.kind = BlindKind::Boss(BossBlinds::Psychich);
    game.state.blind.score_requirement = 1;
    assert!(!game.has_certain_winning_hand().unwrap());
    assert!(Game::new(965).has_certain_winning_hand().is_err());
}

#[test]
fn counterfactual_state_copy_preserves_rng_stream_and_buffer_position() {
    let mut game = king_game(966, Enhancement::None);
    game.state.rng.set_stream(77);
    game.state.rng.set_word_pos(37);
    let mut copy = game.state.clone();
    assert!(copy.rng == game.state.rng);
    for _ in 0..100 {
        assert_eq!(copy.rng.random::<u64>(), game.state.rng.random::<u64>());
    }
    copy.money += 100;
    copy.deck.add_card_to_deck(game.hand.cards()[0].clone());
    assert_ne!(copy.money, game.state.money);
    assert_ne!(copy.deck.cards().len(), game.state.deck.cards().len());
}

#[test]
fn certified_indices_are_legal_clear_the_target_and_preserve_the_live_game() {
    let mut game = king_game(967, Enhancement::None);
    game.state.blind.score_requirement = 15;
    let before = game.observe().unwrap();
    let indices = game.certain_winning_hand().unwrap().unwrap();
    assert_eq!(indices, vec![0]);
    assert_eq!(game.observe().unwrap(), before);
    game.apply_action(GameAction::PlayCards(indices)).unwrap();
    assert!(game.state.blind.chips_scored >= 15);
    let mut game = king_game(968, Enhancement::Lucky);
    game.state.blind.score_requirement = 100;
    assert!(game.certain_winning_hand().unwrap().is_none());
}

#[test]
fn exact_hand_scores_match_actual_play_and_preserve_live_state() {
    let mut game = king_game(970, Enhancement::None);
    game.hand.add_card(Card::new(
        Rank::King,
        Suit::Spades,
        Enhancement::None,
        Edition::None,
        Seal::None,
    ));
    game.hand.add_card(Card::new(
        Rank::Two,
        Suit::Diamonds,
        Enhancement::None,
        Edition::None,
        Seal::None,
    ));
    game.state.jokers.add(Joker::create_joker(JokerKind::Joker));
    let before = game.observe().unwrap();
    let rng = game.state.clone().rng;
    let scores = game.certain_hand_scores().unwrap().unwrap();
    assert_eq!(scores.len(), 7);
    for item in &scores {
        let mut state = game.state.clone();
        let mut hand = game.hand.clone();
        assert_eq!(
            state
                .play_hand(&mut hand, item.targets.clone())
                .unwrap()
                .score as u64,
            item.score
        );
    }
    let best = scores.iter().map(|item| item.score).max().unwrap();
    assert_eq!(scores.iter().filter(|item| item.score == best).count(), 2);
    assert_eq!(game.observe().unwrap(), before);
    assert!(game.state.rng == rng);
}

#[test]
fn maximum_is_unlabelled_if_any_candidate_is_random_or_inputs_are_hidden() {
    assert!(
        king_game(971, Enhancement::Lucky)
            .certain_hand_scores()
            .unwrap()
            .is_none()
    );
    let mut game = king_game(972, Enhancement::None);
    game.hand.cards_mut()[0].set_face_down(true);
    assert!(game.certain_hand_scores().unwrap().is_none());
    assert!(Game::new(973).certain_hand_scores().is_err());
    let mut game = king_game(974, Enhancement::None);
    game.state.blind.kind = BlindKind::Boss(BossBlinds::Psychich);
    let scores = game.certain_hand_scores().unwrap().unwrap();
    assert_eq!(scores.len(), 1);
    assert_eq!(scores[0].score, 0);
    game.state.blind.hands_remaining = 0;
    assert!(game.certain_hand_scores().unwrap().is_none());
}

#[test]
fn discard_breaks_win_requires_every_certified_winning_subset_to_be_hit() {
    let mut game = king_game(980, Enhancement::None);
    game.hand.add_card(Card::new(
        Rank::King,
        Suit::Spades,
        Enhancement::None,
        Edition::None,
        Seal::None,
    ));
    game.state.blind.score_requirement = 15;
    let before = game.observe().unwrap();
    let rng = game.state.clone().rng;

    // Both single kings are winning subsets, so discarding only one leaves a win.
    assert!(!game.discard_breaks_win(&[0]).unwrap());
    // Discarding both indices intersects every winning subset.
    assert!(game.discard_breaks_win(&[0, 1]).unwrap());
    assert_eq!(game.observe().unwrap(), before);
    assert!(game.state.rng == rng);
}

#[test]
fn discard_breaks_win_is_false_without_a_certified_win() {
    let mut game = king_game(981, Enhancement::None);
    game.state.blind.score_requirement = 16;
    assert!(!game.discard_breaks_win(&[0]).unwrap());

    // A stochastic winning outcome is not engine-certified.
    let mut lucky = king_game(982, Enhancement::Lucky);
    lucky.state.blind.score_requirement = 100;
    assert!(!lucky.discard_breaks_win(&[0]).unwrap());
}

#[test]
fn discarding_the_only_winning_subset_destroys_the_win() {
    let mut game = king_game(983, Enhancement::None);
    game.hand.add_card(Card::new(
        Rank::King,
        Suit::Spades,
        Enhancement::None,
        Edition::None,
        Seal::None,
    ));
    // Only the pair is a certified winner; either single king scores 15.
    game.state.blind.score_requirement = 60;
    assert_eq!(game.certain_winning_hand().unwrap(), Some(vec![0, 1]));
    assert!(game.discard_breaks_win(&[0]).unwrap());
    assert!(game.discard_breaks_win(&[1]).unwrap());
    assert!(game.discard_breaks_win(&[0, 1]).unwrap());

    // Invalid discard targets return false without making action rejection fail.
    assert!(!game.discard_breaks_win(&[]).unwrap());
    assert!(!game.discard_breaks_win(&[0, 0]).unwrap());
    assert!(!game.discard_breaks_win(&[0, 2]).unwrap());
    assert!(!game.discard_breaks_win(&[usize::MAX]).unwrap());
}
