use super::*;

fn boss_offer(seed: u64, boss: BossBlinds) -> Game {
    let mut game = Game::new(seed);
    game.blind_stage = BlindStage::Boss;
    game.state.blind_selector.set_boss(boss);
    game
}

#[test]
fn neutral_boss_starts_disable_every_boss_before_dealing() {
    for boss in BossBlinds::ALL {
        let mut game = boss_offer(801, boss);
        let hands = game.state.blind.hands_per_blind;
        let discards = game.state.blind.discards_per_blind;
        game.start_boss_practice().unwrap();
        assert_eq!(
            game.decision_point(),
            DecisionPoint::PlayingHand,
            "{boss:?}"
        );
        assert_eq!(game.state.blind.score_requirement, 600, "{boss:?}");
        assert!(game.state.blind.boss_ability_disabled, "{boss:?}");
        assert_eq!(game.state.blind.hands_remaining, hands, "{boss:?}");
        assert_eq!(game.state.blind.discards_remaining, discards, "{boss:?}");
        assert_eq!(game.hand.cards().len(), 8, "{boss:?}");
        assert!(
            game.hand
                .cards()
                .iter()
                .all(|c| !c.is_debuffed() && !c.is_face_down()),
            "{boss:?}"
        );
        assert_eq!(game.state.blind.forced_card_index, None);
    }
}

#[test]
fn normal_boss_selection_keeps_its_ability() {
    let mut game = boss_offer(802, BossBlinds::Manacle);
    game.apply_action(GameAction::SelectBlind(game.available_blind()))
        .unwrap();
    assert!(!game.state.blind.boss_ability_disabled);
    assert_eq!(game.hand.cards().len(), 7);
}

#[test]
fn practice_rejects_wrong_phase_offer_and_ante_without_mutation() {
    let mut game = Game::new(803);
    let before = game.observe().unwrap();
    assert!(game.start_boss_practice().is_err());
    assert_eq!(game.observe().unwrap(), before);
    let mut game = boss_offer(804, BossBlinds::Pillar);
    game.state.counters.ante = 2;
    let before = game.observe().unwrap();
    assert!(game.start_boss_practice().is_err());
    assert_eq!(game.observe().unwrap(), before);
    game.state.counters.ante = 1;
    game.start_boss_practice().unwrap();
    let before = game.observe().unwrap();
    assert!(game.start_boss_practice().is_err());
    assert_eq!(game.observe().unwrap(), before);
}
