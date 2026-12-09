use crate::core::card::Card;
use crate::core::deck::Deck;
use crate::core::enums::{Decks, Edition, Enhancement, Rank, Seal, Suit};
use crate::core::hand::HandCard;
use chacha20::ChaCha12Rng;
use rand::SeedableRng;

#[test]
fn card_mutations_update_card_identity_and_values() {
    let mut card = Card::new(
        Rank::Seven,
        Suit::Spades,
        Enhancement::None,
        Edition::None,
        Seal::None,
    );
    let initial_id = card.id();

    card.set_rank(Rank::Ace);
    card.set_suit(Suit::Hearts);
    card.set_enhancement(Enhancement::Glass);
    card.set_edition(Edition::Polychrome);
    card.set_seal(Seal::Red);

    assert_eq!(card.rank(), Rank::Ace as u16);
    assert_eq!(card.suit(), Suit::Hearts as u16);
    assert!([Enhancement::Glass as u16].contains(&(card.enhancement())));
    assert!([Edition::Polychrome as u16].contains(&(card.edition())));
    assert!([Seal::Red as u16].contains(&(card.seal())));
    assert_ne!(card.id(), initial_id);
}

#[test]
fn deck_drawing_retains_storage_and_reset_rebuilds_availability() {
    let mut rng = ChaCha12Rng::seed_from_u64(1);
    let mut deck = Deck::new(Decks::Red, &mut rng);

    let drawn = deck.draw_cards(2);
    assert_eq!(drawn.len(), 2);
    assert_eq!(deck.size(), 50);

    assert_eq!(deck.owned_cards().count(), 52);
    assert!(drawn.iter().all(|entry| deck.card(entry.slot).is_some()));

    deck.reset_draw_order();
    assert_eq!(deck.size(), 52);
    assert_eq!(deck.owned_cards().count(), 52);

    assert!(deck.take_draw_card(0).is_some());
    assert_eq!(deck.size(), 51);
    assert!(deck.take_draw_card(100).is_none());
}

#[test]
fn packed_card_feature_names_match_all_variants() {
    use crate::core::enums::{ALL_RANKS, ALL_SUITS};

    for rank in ALL_RANKS {
        assert_eq!(Rank::name(rank as u16), format!("{rank:?}"));
    }
    for suit in ALL_SUITS {
        assert_eq!(Suit::name(suit as u16), format!("{suit:?}"));
    }
    for enhancement in [
        Enhancement::None,
        Enhancement::Stone,
        Enhancement::Gold,
        Enhancement::Bonus,
        Enhancement::Mult,
        Enhancement::Wild,
        Enhancement::Lucky,
        Enhancement::Glass,
        Enhancement::Steel,
    ] {
        assert_eq!(
            Enhancement::name(enhancement as u16),
            format!("{enhancement:?}")
        );
    }
    for seal in [Seal::None, Seal::Gold, Seal::Purple, Seal::Blue, Seal::Red] {
        assert_eq!(Seal::name(seal as u16), format!("{seal:?}"));
    }
    for edition in [
        Edition::None,
        Edition::Foil,
        Edition::Holographic,
        Edition::Polychrome,
    ] {
        assert_eq!(Edition::name(edition as u16), format!("{edition:?}"));
    }
}

#[test]
fn packed_card_feature_names_handle_invalid_values() {
    assert_eq!(Rank::name(0), "Unknown");
    assert_eq!(Rank::name(1), "Unknown");
    assert_eq!(Rank::name(15), "Unknown");
    assert_eq!(Suit::name(4), "Unknown");
    assert_eq!(Enhancement::name(9), "Unknown");
    assert_eq!(Seal::name(5), "Unknown");
    assert_eq!(Edition::name(4), "Unknown");
    for name in [
        Rank::name,
        Suit::name,
        Enhancement::name,
        Seal::name,
        Edition::name,
    ] {
        assert_eq!(name(u16::MAX), "Unknown");
    }
}

#[test]
fn card_display_uses_names_and_separates_features() {
    let mut card = Card::new(
        Rank::Five,
        Suit::Hearts,
        Enhancement::None,
        Edition::None,
        Seal::None,
    );
    assert_eq!(card.to_string(), "Five of Hearts");

    card.set_seal(Seal::Purple);
    card.set_edition(Edition::Foil);
    card.set_enhancement(Enhancement::Glass);
    assert_eq!(card.to_string(), "Purple seal Foil Glass Five of Hearts");

    card.set_enhancement(Enhancement::Stone);
    assert_eq!(card.to_string(), "Purple seal Foil Stone");

    card.set_seal(Seal::None);
    card.set_edition(Edition::None);
    assert_eq!(card.to_string(), "Stone");
}

#[test]
fn packed_card_construction_caches_all_intrinsic_scoring_effects() {
    let card = Card::new(
        Rank::Ace,
        Suit::Spades,
        Enhancement::Bonus,
        Edition::Foil,
        Seal::Red,
    );
    assert_eq!(card.scoring_values.chips, 91.0);
    assert_eq!(card.scoring_values.add_mult, 0.0);
    assert_eq!(card.scoring_values.x_mult, 1.0);
    assert_eq!(card.scoring_values.trigger, 2);

    let stone = Card::new(
        Rank::Ace,
        Suit::Hearts,
        Enhancement::Stone,
        Edition::None,
        Seal::None,
    );
    assert_eq!(stone.scoring_values.chips, 50.0);
    assert!(!stone.is_face_card());
    assert!(!stone.is_low_card());
}

#[test]
fn packed_card_replacements_preserve_bonuses_and_other_fields() {
    let mut card = Card::new(
        Rank::Queen,
        Suit::Diamonds,
        Enhancement::Glass,
        Edition::Holographic,
        Seal::Red,
    );
    card.scoring_values_mut().chips += 7.0;
    card.set_enhancement(Enhancement::Bonus);
    assert_eq!(card.scoring_values.chips, 47.0);
    assert_eq!(card.scoring_values.x_mult, 1.0);
    card.set_edition(Edition::Polychrome);
    card.set_edition(Edition::Polychrome);
    assert_eq!(card.scoring_values.add_mult, 0.0);
    assert_eq!(card.scoring_values.x_mult, 1.5);
    card.set_seal(Seal::Blue);
    card.set_seal(Seal::Blue);
    assert_eq!(card.scoring_values.trigger, 1);
    card.set_seal(Seal::Red);
    card.set_seal(Seal::Red);
    assert_eq!(card.scoring_values.trigger, 2);

    card.set_enhancement(Enhancement::Stone);
    card.set_rank(Rank::Ace);
    assert_eq!(card.scoring_values.chips, 57.0);
    card.set_enhancement(Enhancement::None);
    assert_eq!(card.scoring_values.chips, 18.0);
    card.set_edition(Edition::None);
    assert_eq!(card.scoring_values.x_mult, 1.0);
    assert_eq!(card.rank(), Rank::Ace as u16);
    assert_eq!(card.suit(), Suit::Diamonds as u16);
    assert_eq!(card.seal(), Seal::Red as u16);
}

#[test]
fn packed_card_concealment_keeps_the_first_snapshot_until_revealed() {
    let mut card = Card::new(
        Rank::Two,
        Suit::Hearts,
        Enhancement::None,
        Edition::None,
        Seal::None,
    );
    let original = card.inspectable_properties();
    card.set_face_down(true);
    card.set_rank(Rank::Ace);
    card.set_enhancement(Enhancement::Glass);
    card.set_face_down(true);
    assert_eq!(card.inspectable_properties(), original);
    card.set_face_down(false);
    let revealed = card.inspectable_properties();
    assert_eq!(revealed.card_information, card.id());
    assert_eq!(revealed.scoring_values, card.scoring_values);
    assert_ne!(revealed, original);
}

#[test]
fn packed_card_face_detection_excludes_number_and_stone_cards() {
    let mut card = Card::new(
        Rank::Two,
        Suit::Clubs,
        Enhancement::None,
        Edition::None,
        Seal::None,
    );
    assert!(!card.is_face_card());
    assert!(card.is_low_card());
    card.set_rank(Rank::King);
    assert!(card.is_face_card());
    assert!(!card.is_low_card());
    card.set_enhancement(Enhancement::Stone);
    assert!(!card.is_face_card());
}

#[test]
fn packed_card_copy_transfers_cached_bonuses_without_transient_state() {
    let mut source = Card::new(
        Rank::Ace,
        Suit::Hearts,
        Enhancement::Glass,
        Edition::Polychrome,
        Seal::Red,
    );
    source.scoring_values_mut().chips += 7.0;
    source.set_debuffed(true);
    source.mark_played(2);
    let mut target = Card::new(
        Rank::Two,
        Suit::Clubs,
        Enhancement::None,
        Edition::None,
        Seal::None,
    );
    target.set_face_down(true);
    let before = target.inspectable_properties();
    target.copy_properties_from(&source);
    assert_eq!(target.id(), source.id());
    assert_eq!(target.scoring_values, source.scoring_values);
    assert!(!target.is_debuffed());
    assert_eq!(target.last_played_ante, None);
    assert!(target.is_face_down());
    assert_eq!(target.inspectable_properties(), before);
    target.set_face_down(false);
    assert_eq!(
        target.inspectable_properties().card_information,
        source.id()
    );
}

fn plain_card() -> Card {
    Card::new(
        Rank::Ace,
        Suit::Spades,
        Enhancement::None,
        Edition::None,
        Seal::None,
    )
}

#[test]
fn draws_consume_only_live_slots_and_exhaust_without_repeating() {
    let mut rng = ChaCha12Rng::seed_from_u64(901);
    for (kind, count) in [
        (Decks::Red, 52),
        (Decks::Abandoned, 40),
        (Decks::Erratic, 52),
    ] {
        let mut deck = Deck::new(kind, &mut rng);
        assert!(deck.draw_cards(0).is_empty());
        assert_eq!(deck.size(), count);
        let drawn = deck.draw_cards(100);
        assert_eq!(drawn.len(), usize::from(count));
        let slots = drawn
            .iter()
            .map(|entry| entry.slot)
            .collect::<std::collections::HashSet<_>>();
        assert_eq!(slots.len(), drawn.len());
        for entry in &drawn {
            assert_ne!(entry.information, 0);
            assert_eq!(deck.card(entry.slot).unwrap().id(), entry.information);
        }
        assert_eq!(deck.owned_cards().count(), drawn.len());
        assert_eq!(deck.size(), 0);
        assert!(deck.draw_cards(1).is_empty());
    }
}

#[test]
fn duplicate_removal_uses_the_exact_slot_and_reuses_it_without_resurrection() {
    let mut rng = ChaCha12Rng::seed_from_u64(902);
    let mut deck = Deck::new(Decks::Red, &mut rng);
    for entry in deck.draw_cards(52) {
        deck.remove_card_from_deck(entry);
    }
    let first = deck.add_card_to_deck(plain_card());
    let second = deck.add_card_to_deck(plain_card());
    let third = deck.add_card_to_deck(plain_card());
    assert_eq!(deck.draw_cards(1), vec![third]);

    let removed = deck.remove_card_from_deck(second).unwrap();
    assert_eq!(removed.id(), first.information);
    assert_eq!(
        deck.matching_slots(first.information)
            .unwrap()
            .iter()
            .copied()
            .collect::<Vec<_>>(),
        vec![first.slot, third.slot]
    );
    assert!(deck.remove_card_from_deck(second).is_none());
    assert!(deck.card(usize::MAX).is_none());
    assert!(deck.take_draw_card(99).is_none());
    let mut replacement = plain_card();
    replacement.set_rank(Rank::Two);
    let replacement = deck.add_card_to_deck(replacement);
    assert_eq!(replacement.slot, second.slot);
    deck.reset_draw_order();
    deck.reset_draw_order();
    let drawn = deck.draw_cards(100);
    assert_eq!(drawn, vec![third, replacement, first]);
    assert_eq!(deck.owned_cards().count(), 3);
}

#[test]
fn editing_an_occurrence_keeps_hand_information_and_duplicate_lookup_in_sync() {
    let mut rng = ChaCha12Rng::seed_from_u64(903);
    let mut deck = Deck::new(Decks::Red, &mut rng);
    for entry in deck.draw_cards(52) {
        deck.remove_card_from_deck(entry);
    }
    deck.add_card_to_deck(plain_card());
    deck.add_card_to_deck(plain_card());
    let mut drawn = deck.draw_cards(2);
    let original = drawn[0].information;
    {
        deck.update_card(&mut drawn[1], |card| {
            card.set_rank(Rank::Two);
            card.scoring_values_mut().chips += 5.0;
        })
        .unwrap();
    }
    assert_ne!(drawn[1].information, original);
    assert_eq!(deck.card(drawn[1].slot).unwrap().scoring_values.chips, 7.0);
    assert_eq!(deck.card(drawn[0].slot).unwrap().scoring_values.chips, 11.0);
    assert_eq!(
        deck.matching_slots(original)
            .unwrap()
            .iter()
            .copied()
            .collect::<Vec<_>>(),
        vec![drawn[0].slot]
    );
    assert_eq!(
        deck.matching_slots(drawn[1].information)
            .unwrap()
            .iter()
            .copied()
            .collect::<Vec<_>>(),
        vec![drawn[1].slot]
    );
    drop(drawn.clone());
    deck.reset_draw_order();
    assert_eq!(deck.draw_cards(2), drawn);
    let key = drawn[1].information;
    deck.remove_card_from_deck(drawn[1]).unwrap();
    assert!(deck.matching_slots(key).is_none());
}

#[test]
fn storage_grows_beyond_u8_slots_without_moving_existing_cards() {
    let mut rng = ChaCha12Rng::seed_from_u64(904);
    let mut deck = Deck::new(Decks::Red, &mut rng);
    for entry in deck.draw_cards(52) {
        deck.remove_card_from_deck(entry);
    }
    let entries = (0..300)
        .map(|chips| {
            let mut card = plain_card();
            card.scoring_values_mut().chips = f64::from(chips);
            deck.add_card_to_deck(card)
        })
        .collect::<Vec<_>>();
    assert_eq!(entries[299].slot, 299);
    assert_eq!(
        deck.matching_slots(entries[0].information).unwrap().len(),
        300
    );
    assert_eq!(
        deck.draw_cards(500),
        entries.iter().rev().copied().collect::<Vec<_>>()
    );
    for (chips, entry) in entries.iter().enumerate() {
        assert_eq!(
            deck.card(entry.slot).unwrap().scoring_values.chips,
            chips as f64
        );
    }
}

#[test]
fn shuffle_changes_only_draw_order_and_is_reproducible() {
    let mut left_rng = ChaCha12Rng::seed_from_u64(905);
    let mut right_rng = ChaCha12Rng::seed_from_u64(905);
    let mut left = Deck::new(Decks::Checkered, &mut left_rng);
    let mut right = Deck::new(Decks::Checkered, &mut right_rng);
    let before = left.draw_order().to_vec();
    let stored = before
        .iter()
        .map(|&slot| (slot, left.card(slot).unwrap().id()))
        .collect::<Vec<_>>();
    left.shuffle(&mut left_rng);
    right.shuffle(&mut right_rng);
    assert_eq!(left.draw_order(), right.draw_order());
    assert_ne!(left.draw_order(), &before);
    for (slot, id) in stored {
        assert_eq!(left.card(slot).unwrap().id(), id);
        assert!(left.matching_slots(id).unwrap().contains(&slot));
    }
}

#[test]
fn ordinary_deck_construction_leaves_shuffling_to_the_game() {
    let mut rng = ChaCha12Rng::seed_from_u64(906);
    let before = rng.get_word_pos();
    let mut deck = Deck::new(Decks::Red, &mut rng);
    assert_eq!(rng.get_word_pos(), before);
    assert_eq!(deck.draw_order(), &(0..52).collect::<Vec<_>>());
    let drawn = deck.draw_cards(2);
    assert_eq!(
        drawn.iter().map(|entry| entry.slot).collect::<Vec<_>>(),
        vec![51, 50]
    );
    assert_eq!(deck.owned_cards().count(), 52);
    assert_eq!(deck.size(), 50);
}

#[test]
fn updating_bonuses_preserves_the_packed_lookup_and_other_occurrences() {
    let mut rng = ChaCha12Rng::seed_from_u64(907);
    let mut deck = Deck::new(Decks::Red, &mut rng);
    let mut first = deck.register_card(plain_card());
    let second = deck.register_card(plain_card());
    let slots = deck.matching_slots(first.information).unwrap().clone();
    let result = deck.update_card(&mut first, |card| {
        card.scoring_values_mut().chips += 5.0;
        card.scoring_values.chips
    });
    assert_eq!(result, Some(16.0));
    assert_eq!(deck.matching_slots(first.information), Some(&slots));
    assert_eq!(first.information, second.information);
    assert_eq!(deck.card(first.slot).unwrap().scoring_values.chips, 16.0);
    assert_eq!(deck.card(second.slot).unwrap().scoring_values.chips, 11.0);
}

#[test]
fn updating_a_missing_slot_is_inert() {
    let mut rng = ChaCha12Rng::seed_from_u64(908);
    let mut deck = Deck::new(Decks::Red, &mut rng);
    let order = deck.draw_order().to_vec();
    for slot in [63, usize::MAX] {
        let mut entry = HandCard {
            information: 123,
            slot,
        };
        let mut invoked = false;
        assert_eq!(deck.update_card(&mut entry, |_| invoked = true), None);
        assert!(!invoked);
        assert_eq!(entry.information, 123);
        assert!(deck.matching_slots(123).is_none());
    }
    assert_eq!(deck.draw_order(), order);
    assert_eq!(deck.owned_cards().count(), 52);
}
