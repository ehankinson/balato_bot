use super::*;

use crate::core::enums::{Consumable, Planet, PokerHand, Spectral, Tarot};
use crate::core::joker::Joker;
use crate::core::joker_types::JokerKind;
use crate::core::pack::{
    BoosterPackKind, BoosterPackSize, PackError, PackOption, RARE_PACK_ROLL_DENOMINATOR,
    SHOP_PACK_WEIGHTS, ShopPack, consumable_available_in_pack, joker_available_in_pack,
    rare_pack_roll_succeeds,
};
use crate::core::shop::{ShopItem, ShopState};

#[test]
fn pack_size_controls_option_and_selection_counts() {
    let standard = ShopPack::new(BoosterPackKind::Standard, BoosterPackSize::Normal, 4);
    let mega = ShopPack::new(BoosterPackKind::Standard, BoosterPackSize::Mega, 8);
    let buffoon = ShopPack::new(BoosterPackKind::Buffoon, BoosterPackSize::Jumbo, 6);

    assert_eq!(standard.option_count(), 3);
    assert_eq!(standard.choices(), 1);
    assert_eq!(mega.option_count(), 5);
    assert_eq!(mega.choices(), 2);
    assert_eq!(buffoon.option_count(), 4);
    assert_eq!(buffoon.choices(), 1);
}

#[test]
fn opening_and_choosing_a_standard_pack_adds_a_card_to_the_deck() {
    let mut state = GameState::new(25);
    let starting_size = state.deck_size();
    let pack = ShopPack::new(BoosterPackKind::Standard, BoosterPackSize::Normal, 4);
    let mut opening = pack.open(&mut state);

    assert_eq!(opening.options().len(), 3);
    assert!(matches!(opening.options()[0], PackOption::PlayingCard(_)));
    opening.select(0, &mut state).unwrap();

    assert_eq!(state.deck_size(), starting_size + 1);
}

#[test]
fn pack_selection_is_atomic_when_the_selection_is_invalid() {
    let mut state = GameState::new(26);
    let pack = ShopPack::new(BoosterPackKind::Buffoon, BoosterPackSize::Mega, 8);
    let mut opening = pack.open(&mut state);

    assert_eq!(
        opening.select(usize::MAX, &mut state),
        Err(PackError::InvalidSelection)
    );
    assert!(state.jokers.as_slice().is_empty());
}

#[test]
fn buying_and_opening_a_pack_charges_the_discounted_price() {
    let mut state = GameState::new(27);
    state.money = 10;
    state
        .redeem_voucher(crate::core::enums::Vouchers::ClearanceSale)
        .unwrap();
    let mut shop = ShopState::new();
    shop.add_pack(ShopPack::new(
        BoosterPackKind::Arcana,
        BoosterPackSize::Normal,
        4,
    ))
    .unwrap();

    let opening = shop.buy_and_open_pack(0, &mut state).unwrap();

    assert_eq!(state.money, 7);
    assert_eq!(shop.packs.len(), 0);
    assert_eq!(opening.options().len(), 3);
    assert!(matches!(opening.options()[0], PackOption::Consumable(_)));
}

#[test]
fn shop_pack_weights_match_the_configured_distribution() {
    let weights = SHOP_PACK_WEIGHTS.map(|choice| choice.3);

    assert_eq!(
        weights,
        [
            400, 200, 50, 400, 200, 50, 400, 200, 50, 120, 60, 15, 60, 30, 7,
        ]
    );
    assert_eq!(weights.into_iter().sum::<u32>(), 2242);
}

#[test]
fn telescope_forces_the_first_planet_even_when_already_owned() {
    let mut state = GameState::new(28);
    state.counters.poker_hands_played[PokerHand::Pair as usize - 1] = 1;
    state
        .add_consumable(Consumable::Planet(Planet::Mercury))
        .unwrap();
    state
        .redeem_voucher(crate::core::enums::Vouchers::Telescope)
        .unwrap();
    let pack = ShopPack::new(BoosterPackKind::Celestial, BoosterPackSize::Normal, 4);
    let opening = pack.open(&mut state);
    assert!(matches!(
        opening.options()[0],
        PackOption::Consumable(Consumable::Planet(Planet::Mercury))
    ));
    assert!(opening.options()[1..].iter().all(|option| !matches!(
        option,
        PackOption::Consumable(Consumable::Planet(Planet::Mercury))
    )));
}

#[test]
fn arcana_and_spectral_packs_exclude_shop_and_owned_cards_without_showman() {
    let mut state = GameState::new(29);
    state.shop.add_item(ShopItem::Consumable {
        consumable: Consumable::Tarot(Tarot::Fool),
        price: 3,
    });
    state
        .add_consumable(Consumable::Tarot(Tarot::Magician))
        .unwrap();

    let arcana = ShopPack::new(BoosterPackKind::Arcana, BoosterPackSize::Mega, 8).open(&mut state);
    assert!(arcana.options().iter().all(|option| {
        !matches!(
            option,
            PackOption::Consumable(Consumable::Tarot(Tarot::Fool | Tarot::Magician))
        )
    }));

    assert!(!consumable_available_in_pack(
        &state,
        Consumable::Tarot(Tarot::Fool),
        &[]
    ));
    assert!(!consumable_available_in_pack(
        &state,
        Consumable::Tarot(Tarot::Magician),
        &[]
    ));
}

#[test]
fn celestial_packs_exclude_shop_and_owned_planets_without_showman() {
    let mut state = GameState::new(32);
    state.shop.add_item(ShopItem::Consumable {
        consumable: Consumable::Planet(Planet::Mercury),
        price: 3,
    });
    state
        .add_consumable(Consumable::Planet(Planet::Venus))
        .unwrap();

    let opening =
        ShopPack::new(BoosterPackKind::Celestial, BoosterPackSize::Mega, 8).open(&mut state);

    assert!(opening.options().iter().all(|option| {
        !matches!(
            option,
            PackOption::Consumable(Consumable::Planet(Planet::Mercury | Planet::Venus))
        )
    }));
}

#[test]
fn showman_allows_pack_duplicates_and_cards_seen_elsewhere() {
    let mut state = GameState::new(30);
    state.jokers.add(Joker::create_joker(
        crate::core::joker_types::JokerKind::Showman,
    ));
    state.shop.add_item(ShopItem::Consumable {
        consumable: Consumable::Tarot(Tarot::Fool),
        price: 3,
    });
    state
        .add_consumable(Consumable::Tarot(Tarot::Magician))
        .unwrap();

    assert!(consumable_available_in_pack(
        &state,
        Consumable::Tarot(Tarot::Fool),
        &[Consumable::Tarot(Tarot::Fool)]
    ));
    assert!(consumable_available_in_pack(
        &state,
        Consumable::Tarot(Tarot::Magician),
        &[Consumable::Tarot(Tarot::Magician)]
    ));
    assert!(consumable_available_in_pack(
        &state,
        Consumable::Planet(Planet::Mercury),
        &[Consumable::Planet(Planet::Mercury)]
    ));
}

#[test]
fn showman_allows_duplicates_for_every_pack_family() {
    let mut state = GameState::new(34);
    state.consumable_capacity = 4;
    state.jokers.add(Joker::create_joker(JokerKind::Showman));
    state.jokers.add(Joker::create_joker(JokerKind::Joker));
    state
        .add_consumable(Consumable::Tarot(Tarot::Fool))
        .unwrap();
    state
        .add_consumable(Consumable::Planet(Planet::Mercury))
        .unwrap();
    state
        .add_consumable(Consumable::Spectral(Spectral::Aura))
        .unwrap();

    assert!(consumable_available_in_pack(
        &state,
        Consumable::Tarot(Tarot::Fool),
        &[Consumable::Tarot(Tarot::Fool)]
    ));
    assert!(consumable_available_in_pack(
        &state,
        Consumable::Planet(Planet::Mercury),
        &[Consumable::Planet(Planet::Mercury)]
    ));
    assert!(consumable_available_in_pack(
        &state,
        Consumable::Spectral(Spectral::Aura),
        &[Consumable::Spectral(Spectral::Aura)]
    ));
    assert!(joker_available_in_pack(
        &state,
        JokerKind::Joker,
        &[JokerKind::Joker]
    ));

    let standard =
        ShopPack::new(BoosterPackKind::Standard, BoosterPackSize::Normal, 4).open(&mut state);
    assert!(
        standard
            .options()
            .iter()
            .all(|option| matches!(option, PackOption::PlayingCard(_)))
    );
}

#[test]
fn packs_do_not_repeat_consumables_without_showman() {
    let state = GameState::new(31);
    let card = Consumable::Spectral(Spectral::Aura);

    assert!(!consumable_available_in_pack(&state, card, &[card]));
}

#[test]
fn buffoon_packs_do_not_repeat_owned_or_visible_jokers_without_showman() {
    let mut state = GameState::new(33);
    state.jokers.add(Joker::create_joker(JokerKind::Joker));
    state.shop.add_item(ShopItem::Joker {
        joker: Joker::create_joker(JokerKind::Greedy),
        price: 4,
    });

    let opening =
        ShopPack::new(BoosterPackKind::Buffoon, BoosterPackSize::Mega, 8).open(&mut state);

    assert!(opening.options().iter().all(|option| {
        !matches!(
            option,
            PackOption::Joker(joker)
                if matches!(joker.kind(), JokerKind::Joker | JokerKind::Greedy)
        )
    }));
}

#[test]
fn rare_pack_probability_uses_the_0_3_percent_boundary() {
    assert!(rare_pack_roll_succeeds(0));
    assert!(rare_pack_roll_succeeds(2));
    assert!(!rare_pack_roll_succeeds(3));
    assert!(!rare_pack_roll_succeeds(RARE_PACK_ROLL_DENOMINATOR - 1));
    assert_eq!(
        (0..RARE_PACK_ROLL_DENOMINATOR)
            .filter(|&r| rare_pack_roll_succeeds(r))
            .count(),
        3
    );
}

#[test]
fn black_hole_replaces_celestial_and_spectral_slots_at_rare_rates() {
    for kind in [BoosterPackKind::Celestial, BoosterPackKind::Spectral] {
        let mut black_holes = 0;
        for seed in 0..2_000 {
            let mut state = GameState::new(seed);
            let opening = ShopPack::new(kind, BoosterPackSize::Mega, 8).open(&mut state);
            let count = opening
                .options()
                .iter()
                .filter(|option| {
                    matches!(
                        option,
                        PackOption::Consumable(Consumable::Spectral(Spectral::BlackHole))
                    )
                })
                .count();
            assert!(count <= 1, "duplicates require Showman");
            black_holes += count;
        }
        // Fixed seeded samples catch both a missing roll and the old ordinary
        // ~1/17 Spectral draw; the exact 3/1000 boundary is tested separately.
        assert!((8..=65).contains(&black_holes), "{kind:?}: {black_holes}");
    }
}

#[test]
fn black_hole_preserves_the_telescope_guarantee_and_respects_ownership() {
    for seed in 0..2_000 {
        let mut state = GameState::new(seed);
        state
            .redeem_voucher(crate::core::enums::Vouchers::Telescope)
            .unwrap();
        let pack = ShopPack::new(BoosterPackKind::Celestial, BoosterPackSize::Normal, 4);
        let opening = pack.open(&mut state);
        assert!(matches!(
            opening.options()[0],
            PackOption::Consumable(Consumable::Planet(Planet::Pluto))
        ));
        state
            .add_consumable(Consumable::Spectral(Spectral::BlackHole))
            .unwrap();
        for kind in [BoosterPackKind::Celestial, BoosterPackKind::Spectral] {
            let opening = ShopPack::new(kind, BoosterPackSize::Mega, 8).open(&mut state);
            assert!(opening.options().iter().all(|option| !matches!(
                option,
                PackOption::Consumable(Consumable::Spectral(Spectral::BlackHole))
            )));
        }
    }
}

#[test]
fn exhausted_regular_spectral_pack_pool_never_falls_back_to_rare_cards() {
    let mut state = GameState::new(834);
    for card in Spectral::ALL {
        state
            .consumables
            .push(crate::core::consumable::OwnedConsumable::new(
                Consumable::Spectral(card),
                4,
            ));
    }
    for _ in 0..500 {
        let opening =
            ShopPack::new(BoosterPackKind::Spectral, BoosterPackSize::Mega, 8).open(&mut state);
        assert!(opening.options().iter().all(|o| matches!(o,
            PackOption::Consumable(Consumable::Spectral(s)) if !s.is_pack_only())));
    }
}

#[test]
fn joker_generated_spectrals_exclude_pack_only_cards() {
    let mut state = GameState::new(835);
    for _ in 0..1_000 {
        state.consumables.clear();
        state.materialize_generated_effects(
            &[JokerOperation::GenerateConsumable {
                kind: GeneratedConsumable::Spectral,
                count: 1,
            }],
            &mut [],
            None,
        );
        assert!(matches!(state.consumables[0].consumable,
            Consumable::Spectral(s) if !s.is_pack_only()));
    }
}
