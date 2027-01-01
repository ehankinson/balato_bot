use crate::core::enums::Rank;
use crate::core::joker_types::{
    JokerDefinition, JokerEdition, JokerKind, JokerRarity, JokerState, JokerStickers,
};
use chacha20::ChaCha12Rng;
use rand::RngExt;
use rand::prelude::IndexedRandom;

#[path = "joker_collection.rs"]
mod collection;
#[path = "joker_events.rs"]
mod events;
#[path = "joker_groups.rs"]
mod groups;
#[path = "joker_observation.rs"]
mod observation;
#[path = "joker_rules.rs"]
mod rules;
pub use collection::Jokers;
pub(crate) use events::{copies_event, execute_joker};
pub(crate) use observation::JokerValueKey;
pub(crate) use rules::collect_modifiers;

/// One owned Joker. Fixed ability rules and metadata belong to its kind's
/// definition; only properties that can differ between instances live here.
#[derive(Clone)]
pub struct Joker {
    kind: JokerKind,
    edition: JokerEdition,
    stickers: JokerStickers,
    /// Temporary disabling, separate from an expired Perishable sticker.
    debuffed: bool,
    face_down: bool,
    sell_value_bonus: u16,
    state: JokerState,
}

#[cfg(test)]
#[path = "tests/joker_capacity.rs"]
mod capacity_tests;

#[cfg(test)]
#[path = "tests/joker_execution_plan.rs"]
mod execution_plan_tests;

#[cfg(test)]
#[path = "tests/joker_modifier_cache.rs"]
mod modifier_cache_tests;

#[cfg(test)]
#[path = "tests/joker_execution.rs"]
mod execution_tests;

#[cfg(test)]
#[path = "tests/joker_hub.rs"]
mod hub_tests;

impl Joker {
    pub(crate) fn definition(&self) -> &'static JokerDefinition {
        self.kind.definition()
    }

    pub(crate) fn kind(&self) -> JokerKind {
        self.kind
    }

    pub(crate) fn edition(&self) -> JokerEdition {
        self.edition
    }

    pub(crate) fn has_scoring_edition(&self) -> bool {
        matches!(
            self.edition,
            JokerEdition::Foil | JokerEdition::Holographic | JokerEdition::Polychrome
        )
    }

    pub(crate) fn edition_action(&self) -> crate::core::joker_types::JokerAction {
        use crate::core::joker_types::JokerAction;
        if self.is_debuffed() {
            return JokerAction::None;
        }
        match self.edition {
            JokerEdition::Foil => JokerAction::AddChips(50.0),
            JokerEdition::Holographic => JokerAction::AddMult(10.0),
            JokerEdition::Polychrome => JokerAction::MultiplyMult(1.5),
            JokerEdition::None | JokerEdition::Negative => JokerAction::None,
        }
    }

    pub(crate) fn rarity(&self) -> JokerRarity {
        self.definition().rarity
    }

    pub(crate) fn is_face_down(&self) -> bool {
        self.face_down
    }

    pub(crate) fn set_face_down(&mut self, face_down: bool) {
        self.face_down = face_down;
    }

    pub(crate) fn is_debuffed(&self) -> bool {
        self.debuffed || self.perishable_rounds() == Some(0)
    }

    pub(crate) fn is_eternal(&self) -> bool {
        self.stickers.eternal
    }
    pub(crate) fn perishable_rounds(&self) -> Option<u8> {
        self.stickers.perishable_rounds
    }
    pub(crate) fn is_rental(&self) -> bool {
        self.stickers.rental
    }

    pub(crate) fn set_eternal(&mut self) {
        if self.kind.eternal_compatible() && self.stickers.perishable_rounds.is_none() {
            self.stickers.eternal = true;
        }
    }

    pub(crate) fn set_perishable(&mut self) {
        if self.kind.perishable_compatible() && !self.stickers.eternal {
            self.stickers.perishable_rounds = Some(5);
        }
    }

    pub(crate) fn set_rental(&mut self) {
        self.stickers.rental = true;
    }

    pub(crate) fn roll_stickers(
        &mut self,
        stake: crate::core::enums::Stakes,
        rng: &mut ChaCha12Rng,
    ) {
        use crate::core::enums::Stakes;
        if stake as u8 >= Stakes::Black as u8 {
            let roll = rng.random_range(0..100u8);
            if roll >= 70 {
                self.set_eternal();
            } else if stake as u8 >= Stakes::Orange as u8 && roll >= 40 {
                self.set_perishable();
            }
        }
        if stake == Stakes::Gold && rng.random_bool(0.3) {
            self.set_rental();
        }
    }

    pub(crate) fn finish_round_stickers(&mut self) -> i16 {
        if let Some(rounds) = &mut self.stickers.perishable_rounds {
            *rounds = rounds.saturating_sub(1);
        }
        if self.is_rental() { 3 } else { 0 }
    }

    pub(crate) fn set_debuffed(&mut self, debuffed: bool) {
        self.debuffed = debuffed;
    }

    pub(crate) fn sell_value(&self, discount: u8) -> u16 {
        if self.is_rental() {
            return 1u16.saturating_add(self.sell_value_bonus);
        }
        let price =
            (u32::from(self.price()) * u32::from(100u8.saturating_sub(discount)) / 100).max(1);
        (price as u16 / 2)
            .max(1)
            .saturating_add(self.sell_value_bonus)
    }

    pub(crate) fn price(&self) -> u16 {
        if self.is_rental() {
            return 1;
        }
        self.definition().base_price
            + match self.edition {
                JokerEdition::Foil => 2,
                JokerEdition::Holographic => 3,
                JokerEdition::Polychrome | JokerEdition::Negative => 5,
                JokerEdition::None => 0,
            }
    }

    pub(crate) fn set_edition(&mut self, edition: JokerEdition) {
        self.edition = edition;
    }

    pub(crate) fn clear_negative_edition(&mut self) {
        if self.edition == JokerEdition::Negative {
            self.edition = JokerEdition::None;
        }
    }

    pub(crate) fn random_with_rarity(rarity: JokerRarity, rng: &mut ChaCha12Rng) -> Option<Joker> {
        let kinds = JokerKind::ALL
            .iter()
            .copied()
            .filter(|kind| kind.definition().rarity == rarity)
            .collect::<Vec<_>>();
        kinds.choose(rng).copied().map(Joker::create_joker)
    }

    pub(crate) fn random_shop_joker(rng: &mut ChaCha12Rng) -> Joker {
        let kinds = JokerKind::ALL
            .iter()
            .copied()
            .filter(|kind| kind.definition().rarity != JokerRarity::Legendary)
            .collect::<Vec<_>>();
        let kind = kinds.choose(rng).copied().unwrap_or(JokerKind::Joker);
        Joker::create_joker(kind)
    }

    /// Construct one unmodified instance. Fixed rules are read from definition().
    pub(crate) fn create_joker(kind: JokerKind) -> Joker {
        let state = match kind {
            JokerKind::CeremonialDagger
            | JokerKind::RideTheBus
            | JokerKind::Green
            | JokerKind::RedCard
            | JokerKind::FortuneTeller
            | JokerKind::FlashCard
            | JokerKind::SpareTrousers
            | JokerKind::Erosion => JokerState::AccumulatedMult { mult: 0.0 },
            JokerKind::Popcorn => JokerState::AccumulatedMult { mult: 20.0 },

            JokerKind::Runner | JokerKind::SquareJoker | JokerKind::Wee => {
                JokerState::AccumulatedChips { chips: 0.0 }
            }
            JokerKind::Castle => JokerState::Castle {
                chips: 0.0,
                suit: None,
            },
            JokerKind::Loyalty => JokerState::Loyalty { hands_played: 0 },
            JokerKind::ChaosTheClown => JokerState::Chaos { free_reroll: true },
            JokerKind::IceCream => JokerState::AccumulatedChips { chips: 100.0 },

            JokerKind::Constellation
            | JokerKind::Madness
            | JokerKind::Vampire
            | JokerKind::Hologram
            | JokerKind::Obelisk
            | JokerKind::LuckyCat
            | JokerKind::Campfire
            | JokerKind::Glass
            | JokerKind::HitTheRoad
            | JokerKind::Canio => JokerState::AccumulatedMultiplier { multiplier: 1.0 },
            JokerKind::Ramen => JokerState::AccumulatedMultiplier { multiplier: 2.0 },

            JokerKind::Rocket => JokerState::Money { money: 1 },
            JokerKind::TurtleBean => JokerState::HandSize { modifier: 5 },
            JokerKind::ToDoList => JokerState::TargetHand { hand: None },
            JokerKind::MailInRebate => JokerState::TargetRank { rank: None },
            JokerKind::Ancient => JokerState::TargetSuit { suit: None },
            JokerKind::Seltzer => JokerState::Seltzer {
                hands_remaining: 10,
            },
            JokerKind::Idol => JokerState::TargetCard {
                rank: None,
                suit: None,
            },
            JokerKind::Invisible => JokerState::Invisible {
                rounds_completed: 0,
            },
            JokerKind::Yorick => JokerState::Yorick {
                discarded_cards: 0,
                multiplier: 1.0,
            },
            JokerKind::Joker
            | JokerKind::Greedy
            | JokerKind::Lusty
            | JokerKind::Wrathful
            | JokerKind::Gluttonous
            | JokerKind::Jolly
            | JokerKind::Zany
            | JokerKind::Mad
            | JokerKind::Crazy
            | JokerKind::Droll
            | JokerKind::Sly
            | JokerKind::Wily
            | JokerKind::Clever
            | JokerKind::Devious
            | JokerKind::Crafty
            | JokerKind::Half
            | JokerKind::Stencil
            | JokerKind::FourFingers
            | JokerKind::Mime
            | JokerKind::CreditCard
            | JokerKind::Banner
            | JokerKind::MysticSummit
            | JokerKind::Marble
            | JokerKind::EightBall
            | JokerKind::Misprint
            | JokerKind::Dusk
            | JokerKind::RaisedFist
            | JokerKind::Fibonacci
            | JokerKind::Steel
            | JokerKind::ScaryFace
            | JokerKind::Abstract
            | JokerKind::DelayedGratification
            | JokerKind::Hack
            | JokerKind::Pareidolia
            | JokerKind::GrosMichel
            | JokerKind::EvenSteven
            | JokerKind::OddTodd
            | JokerKind::Scholar
            | JokerKind::BusinessCard
            | JokerKind::Supernova
            | JokerKind::Space
            | JokerKind::Egg
            | JokerKind::Burglar
            | JokerKind::Blackboard
            | JokerKind::DNA
            | JokerKind::Splash
            | JokerKind::Blue
            | JokerKind::SixthSense
            | JokerKind::Hiker
            | JokerKind::Faceless
            | JokerKind::Superposition
            | JokerKind::Cavendish
            | JokerKind::CardSharp
            | JokerKind::Seance
            | JokerKind::RiffRaff
            | JokerKind::Shortcut
            | JokerKind::Vagabond
            | JokerKind::Baron
            | JokerKind::Cloud9
            | JokerKind::MidasMask
            | JokerKind::Luchador
            | JokerKind::Photograph
            | JokerKind::GiftCard
            | JokerKind::ReservedParking
            | JokerKind::ToTheMoon
            | JokerKind::Hallucination
            | JokerKind::Juggler
            | JokerKind::Drunkard
            | JokerKind::Stone
            | JokerKind::Golden
            | JokerKind::BaseballCard
            | JokerKind::Bull
            | JokerKind::DietCola
            | JokerKind::TradingCard
            | JokerKind::WalkieTalkie
            | JokerKind::SmileyFace
            | JokerKind::GoldenTicket
            | JokerKind::MrBones
            | JokerKind::Acrobat
            | JokerKind::SockAndBuskin
            | JokerKind::Swashbuckler
            | JokerKind::Troubadour
            | JokerKind::Certificate
            | JokerKind::Smeared
            | JokerKind::Throwback
            | JokerKind::HangingChad
            | JokerKind::RoughGem
            | JokerKind::Bloodstone
            | JokerKind::Arrowhead
            | JokerKind::OnyxAgate
            | JokerKind::Showman
            | JokerKind::FlowerPot
            | JokerKind::Blueprint
            | JokerKind::MerryAndy
            | JokerKind::OopsAll6s
            | JokerKind::SeeingDouble
            | JokerKind::Matador
            | JokerKind::Duo
            | JokerKind::Trio
            | JokerKind::Family
            | JokerKind::Order
            | JokerKind::Tribe
            | JokerKind::Stuntman
            | JokerKind::Brainstorm
            | JokerKind::Satellite
            | JokerKind::ShootTheMoon
            | JokerKind::DriversLicense
            | JokerKind::Cartomancer
            | JokerKind::Astronomer
            | JokerKind::BurntJoker
            | JokerKind::Bootstraps
            | JokerKind::Triboulet
            | JokerKind::Chicot
            | JokerKind::Perkeo => JokerState::None,
        };

        Joker {
            kind,
            edition: JokerEdition::None,
            stickers: JokerStickers::default(),
            debuffed: false,
            face_down: false,
            sell_value_bonus: 0,
            state,
        }
    }
}
