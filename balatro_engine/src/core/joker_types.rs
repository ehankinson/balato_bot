// Joker-specific types live here so the shared game enums remain independent of Joker implementation details.

use crate::core::card::Card;
use crate::core::enums::{BossBlinds, Enhancement, PokerHand, Rank, Suit};
use crate::core::pack::BoosterPackKind;

#[path = "joker_definitions.rs"]
mod definitions;

/// Shared metadata for a Joker kind. Empty subscription slices mean that the
/// ability does not listen to those events. Scoring editions are instance data
/// and do not change the ability's subscriptions.
#[derive(Debug)]
pub(crate) struct JokerDefinition {
    pub base_price: u16,
    pub rarity: JokerRarity,
    pub scoring_phases: &'static [JokerScoringPhase],
    pub copy: Option<CopyType>,
}

/// Persistent stickers on an owned Joker. Temporary boss debuffs are separate.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct JokerStickers {
    pub eternal: bool,
    /// None means no sticker; Some(0) means the sticker has expired.
    pub perishable_rounds: Option<u8>,
    pub rental: bool,
}

/// Mutable ability data only. Fixed bonuses, probabilities and conditions
/// belong in ability handlers, rather than being copied into every instance.
/// The constructor must select the state variant required by the Joker kind.
#[derive(Debug, Default, Clone, PartialEq)]
pub(crate) enum JokerState {
    #[default]
    None,
    AccumulatedChips {
        chips: f64,
    },
    AccumulatedMult {
        mult: f64,
    },
    AccumulatedMultiplier {
        multiplier: f64,
    },
    /// Turtle Bean's changing hand-size modifier.
    HandSize {
        modifier: u16,
    },
    /// Rocket's growing round-end payout.
    Money {
        money: u16,
    },
    /// Ancient Joker's changing suit.
    TargetSuit {
        suit: Option<Suit>,
    },
    /// To Do List's changing poker hand.
    TargetHand {
        hand: Option<PokerHand>,
    },
    /// Mail-In Rebate's changing rank.
    TargetRank {
        rank: Option<Rank>,
    },
    /// The Idol's changing rank and suit.
    TargetCard {
        rank: Option<Rank>,
        suit: Option<Suit>,
    },
    Seltzer {
        hands_remaining: u8,
    },
    Loyalty {
        hands_played: u8,
    },
    Chaos {
        free_reroll: bool,
    },
    Castle {
        chips: f64,
        suit: Option<Suit>,
    },
    Invisible {
        rounds_completed: u8,
    },
    /// Yorick needs both progress toward its next upgrade and its multiplier.
    Yorick {
        discarded_cards: u8,
        multiplier: f64,
    },
}

/// Played-card effects borrow the live owned card mutably; held-card effects
/// only read it. Retrigger checks use their own read-only functions.
#[derive(Debug)]
pub(crate) enum JokerEvent<'a> {
    BeforePlay(BeforePlayInfo<'a>),
    PlayedCard(PlayedCardInfo<'a>),
    HeldCard(HeldCardInfo<'a>),
    JokerScored {
        rarity: JokerRarity,
    },
    AfterHand(AfterHandInfo<'a>),
    Discard(DiscardInfo<'a>),
    PackOpened(PackOpenedInfo),
    PackSkipped,
    DeckChanged(DeckChangedInfo),
    Acquired(DeckChangedInfo),
    BlindSelected {
        is_boss: bool,
    },
    BlindCompleted {
        is_boss: bool,
    },
    RoundStarted,
    RoundCompleted {
        held_cards: &'a [Card],
    },
    CardDestroyed {
        card: &'a Card,
    },
    PlanetCardUsed,
    TarotCardUsed,
    JokerSold {
        kind: JokerKind,
    },
    AfterCardSold,
    AfterPlayerDeath {
        chips_scored: f64,
        required_chips: f64,
    },
    DiscardActionCompleted,
    LuckyCardSucceeded,
    ShopOpened,
    ShopRerolled {
        free: bool,
    },
    BossBlindCompleted,
    ShopClosed,
    BossAbility {
        boss: BossBlinds,
        during_hand_scoring: bool,
    },
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct DeckChangedInfo {
    pub cards_added: u16,
    pub cards_removed: u16,
    pub full_deck_size: u16,
    pub starting_deck_size: u16,
}

/// All card indices and masks refer to positions in the original hand.
#[derive(Debug)]
pub(crate) struct BeforePlayInfo<'a> {
    pub hand: &'a [u16; 32],
    pub played_mask: u32,
    pub scoring_mask: u32,
    pub debuffed_mask: u32,
    pub hand_type: PokerHand,
    pub hands_played: u32,
}

#[derive(Debug)]
pub(crate) struct PlayedCardInfo<'a> {
    pub card: &'a mut Card,
    pub card_index: usize,
    pub hand: &'a [u16; 32],
    pub scoring_mask: u32,
    pub consumable_slots: usize,
    pub modifiers: JokerModifiers,
}

#[derive(Debug)]
pub(crate) struct PlayedRetriggerInfo<'a> {
    pub card: &'a Card,
    pub card_index: usize,
    pub scoring_mask: u32,
    pub hands_remaining: u8,
    pub modifiers: JokerModifiers,
}

#[derive(Debug)]
pub(crate) struct HeldCardInfo<'a> {
    pub card: &'a Card,
    pub card_index: usize,
    pub hand: &'a [u16; 32],
    pub held_mask: u32,
}

#[derive(Debug)]
pub(crate) struct AfterHandInfo<'a> {
    pub hand: &'a [u16; 32],
    pub played_mask: u32,
    pub held_mask: u32,
    pub scoring_mask: u32,
    pub debuffed_mask: u32,
    pub hand_type: PokerHand,
    pub hands_remaining: u8,
    pub discards_remaining: u8,
}

#[derive(Debug)]
pub(crate) struct DiscardInfo<'a> {
    pub hand: &'a [u16; 32],
    pub discarded_mask: u32,
    pub debuffed_mask: u32,
    pub is_discard_action: bool,
    pub hand_type: Option<PokerHand>,
}

#[derive(Debug)]
pub(crate) struct PackOpenedInfo {
    pub kind: BoosterPackKind,
    pub consumable_slots: usize,
}

/// Immutable, freshly observed run/lineup facts. No game mutation or RNG lives
/// here; the only mutable ability data belongs to the selected JokerState.
#[derive(Debug, Default)]
pub(crate) struct JokerGameInfo {
    pub modifiers: JokerModifiers,
    pub money: i16,
    pub consumable_slots: usize,
    pub discards_used: u8,
    pub discards_remaining: u8,
    pub remaining_deck_size: u16,
    pub steel_cards: usize,
    pub stone_cards: usize,
    pub enhanced_cards: usize,
    pub nines: usize,
    pub blinds_skipped: u32,
    pub tarot_cards_used: u32,
    pub used_planets: u16,
    pub poker_table: [crate::core::game_state::PokerHandData; 12],
    pub most_played_hand: PokerHand,
    pub played_hand_types: u16,
    pub joker_capacity: usize,
    pub joker_index: usize,
    pub activation_boundary: usize,
    pub free_reroll_consumed: bool,
    pub jokers: Vec<JokerSummary>,
}

#[derive(Debug)]
pub(crate) struct JokerSummary {
    pub kind: JokerKind,
    pub sell_value: u16,
    pub eternal: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GeneratedConsumable {
    Tarot,
    Planet,
    Spectral,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CardEnhancementChange {
    pub card_index: usize,
    pub enhancement: Enhancement,
}

/// One outcome applied before the next activation. Structured variants keep
/// compound outcomes together without returning a list of independent actions.
#[derive(Debug, Default, Clone, PartialEq)]
pub(crate) enum JokerAction {
    #[default]
    None,
    AddMult(f64),
    MultiplyMult(f64),
    AddChips(f64),
    AddMoney(i16),
    AddChipsAndMult {
        chips: f64,
        mult: f64,
    },
    GenerateTarot,
    CopyCard {
        card_index: usize,
    },
    GenerateConsumable {
        kind: GeneratedConsumable,
        count: u8,
    },
    GenerateJokers {
        rarity: JokerRarity,
        count: u8,
    },
    GenerateStoneCard,
    GenerateSealedCard,
    ChangeEnhancements(Vec<CardEnhancementChange>),
    DestroyPlayedCardAndGenerate {
        card_index: usize,
        kind: GeneratedConsumable,
    },
    DestroyDiscardedCard {
        card_index: usize,
        money: i16,
    },
    UpgradeHand {
        hand: PokerHand,
        levels: u8,
    },
    RemoveJoker {
        index: usize,
    },
    RemoveSelf,
    AdjustBlind {
        hands: i16,
        discards: i16,
    },
    DisableBoss,
    SaveRun,
    AddSellValue(u16),
    AddAllSellValues(u16),
    CopyRandomJoker,
    CopyNegativeConsumable,
    AddDoubleTag,
    RefreshModifiers,
    UseFreeReroll,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JokerScoringPhase {
    None,
    BeforePlay,
    PlayedRetrigger,
    PlayedCard,
    HeldRetrigger,
    HeldCard,
    AfterHand,
    JokerScored,
}

/// Ordered ability indices for each scoring phase. The collection stores only
/// native abilities; a temporary execution plan also contains copied targets.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct JokerGroups {
    pub before_play: Vec<usize>,
    pub played_card_scoring: Vec<usize>,
    pub played_card_retriggers: Vec<usize>,
    pub held_card_effects: Vec<usize>,
    pub held_card_retriggers: Vec<usize>,
    pub after_hand: Vec<usize>,
    pub joker_scored: Vec<usize>,
    /// Original lineup slots, since editions are never copied.
    pub scoring_editions: Vec<usize>,
}

/// Owned temporary scoring data. The resolved lineup's position identifies the
/// original slot; its value identifies the ability to execute at that slot.
/// Dropping this plan needs no cleanup and never changes the owned lineup.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct JokerExecutionPlan {
    pub groups: JokerGroups,
    pub resolved_lineup: Vec<Option<usize>>,
}

#[derive(Debug, PartialEq, Eq, Hash, Clone, Copy)]
pub(crate) enum JokerKind {
    Joker = 1,
    Greedy = 2,
    Lusty = 3,
    Wrathful = 4,
    Gluttonous = 5,
    Jolly = 6,
    Zany = 7,
    Mad = 8,
    Crazy = 9,
    Droll = 10,
    Sly = 11,
    Wily = 12,
    Clever = 13,
    Devious = 14,
    Crafty = 15,
    Half = 16,
    Stencil = 17,
    FourFingers = 18,
    Mime = 19,
    CreditCard = 20,
    CeremonialDagger = 21,
    Banner = 22,
    MysticSummit = 23,
    Marble = 24,
    Loyalty = 25,
    EightBall = 26,
    Misprint = 27,
    Dusk = 28,
    RaisedFist = 29,
    ChaosTheClown = 30,
    Fibonacci = 31,
    Steel = 32,
    ScaryFace = 33,
    Abstract = 34,
    DelayedGratification = 35,
    Hack = 36,
    Pareidolia = 37,
    GrosMichel = 38,
    EvenSteven = 39,
    OddTodd = 40,
    Scholar = 41,
    BusinessCard = 42,
    Supernova = 43,
    RideTheBus = 44,
    Space = 45,
    Egg = 46,
    Burglar = 47,
    Blackboard = 48,
    Runner = 49,
    IceCream = 50,
    DNA = 51,
    Splash = 52,
    Blue = 53,
    SixthSense = 54,
    Constellation = 55,
    Hiker = 56,
    Faceless = 57,
    Green = 58,
    Superposition = 59,
    ToDoList = 60,
    Cavendish = 61,
    CardSharp = 62,
    RedCard = 63,
    Madness = 64,
    SquareJoker = 65,
    Seance = 66,
    RiffRaff = 67,
    Vampire = 68,
    Shortcut = 69,
    Hologram = 70,
    Vagabond = 71,
    Baron = 72,
    Cloud9 = 73,
    Rocket = 74,
    Obelisk = 75,
    MidasMask = 76,
    Luchador = 77,
    Photograph = 78,
    GiftCard = 79,
    TurtleBean = 80,
    Erosion = 81,
    ReservedParking = 82,
    MailInRebate = 83,
    ToTheMoon = 84,
    Hallucination = 85,
    FortuneTeller = 86,
    Juggler = 87,
    Drunkard = 88,
    Stone = 89,
    Golden = 90,
    LuckyCat = 91,
    BaseballCard = 92,
    Bull = 93,
    DietCola = 94,
    TradingCard = 95,
    FlashCard = 96,
    Popcorn = 97,
    SpareTrousers = 98,
    Ancient = 99,
    Ramen = 100,
    WalkieTalkie = 101,
    Seltzer = 102,
    Castle = 103,
    SmileyFace = 104,
    Campfire = 105,
    GoldenTicket = 106,
    MrBones = 107,
    Acrobat = 108,
    SockAndBuskin = 109,
    Swashbuckler = 110,
    Troubadour = 111,
    Certificate = 112,
    Smeared = 113,
    Throwback = 114,
    HangingChad = 115,
    RoughGem = 116,
    Bloodstone = 117,
    Arrowhead = 118,
    OnyxAgate = 119,
    Glass = 120,
    Showman = 121,
    FlowerPot = 122,
    Blueprint = 123,
    Wee = 124,
    MerryAndy = 125,
    OopsAll6s = 126,
    Idol = 127,
    SeeingDouble = 128,
    Matador = 129,
    HitTheRoad = 130,
    Duo = 131,
    Trio = 132,
    Family = 133,
    Order = 134,
    Tribe = 135,
    Stuntman = 136,
    Invisible = 137,
    Brainstorm = 138,
    Satellite = 139,
    ShootTheMoon = 140,
    DriversLicense = 141,
    Cartomancer = 142,
    Astronomer = 143,
    BurntJoker = 144,
    Bootstraps = 145,
    Canio = 146,
    Triboulet = 147,
    Yorick = 148,
    Chicot = 149,
    Perkeo = 150,
}

impl JokerKind {
    /// Blueprint/Brainstorm compatibility for the 150-Joker ruleset.
    /// Source: https://balatrogame.fandom.com/wiki/Blueprint#Incompatible_Jokers
    pub(crate) fn copy_compatible(self) -> bool {
        !matches!(
            self,
            Self::Astronomer
                | Self::ChaosTheClown
                | Self::Chicot
                | Self::Cloud9
                | Self::CreditCard
                | Self::DelayedGratification
                | Self::Drunkard
                | Self::Egg
                | Self::FourFingers
                | Self::GiftCard
                | Self::Golden
                | Self::Invisible
                | Self::Juggler
                | Self::MerryAndy
                | Self::MidasMask
                | Self::MrBones
                | Self::OopsAll6s
                | Self::Pareidolia
                | Self::Rocket
                | Self::Satellite
                | Self::Shortcut
                | Self::Showman
                | Self::SixthSense
                | Self::Smeared
                | Self::Splash
                | Self::ToTheMoon
                | Self::TradingCard
                | Self::Troubadour
                | Self::TurtleBean
        )
    }

    pub(crate) const ALL: [JokerKind; 150] = [
        JokerKind::Joker,
        JokerKind::Greedy,
        JokerKind::Lusty,
        JokerKind::Wrathful,
        JokerKind::Gluttonous,
        JokerKind::Jolly,
        JokerKind::Zany,
        JokerKind::Mad,
        JokerKind::Crazy,
        JokerKind::Droll,
        JokerKind::Sly,
        JokerKind::Wily,
        JokerKind::Clever,
        JokerKind::Devious,
        JokerKind::Crafty,
        JokerKind::Half,
        JokerKind::Stencil,
        JokerKind::FourFingers,
        JokerKind::Mime,
        JokerKind::CreditCard,
        JokerKind::CeremonialDagger,
        JokerKind::Banner,
        JokerKind::MysticSummit,
        JokerKind::Marble,
        JokerKind::Loyalty,
        JokerKind::EightBall,
        JokerKind::Misprint,
        JokerKind::Dusk,
        JokerKind::RaisedFist,
        JokerKind::ChaosTheClown,
        JokerKind::Fibonacci,
        JokerKind::Steel,
        JokerKind::ScaryFace,
        JokerKind::Abstract,
        JokerKind::DelayedGratification,
        JokerKind::Hack,
        JokerKind::Pareidolia,
        JokerKind::GrosMichel,
        JokerKind::EvenSteven,
        JokerKind::OddTodd,
        JokerKind::Scholar,
        JokerKind::BusinessCard,
        JokerKind::Supernova,
        JokerKind::RideTheBus,
        JokerKind::Space,
        JokerKind::Egg,
        JokerKind::Burglar,
        JokerKind::Blackboard,
        JokerKind::Runner,
        JokerKind::IceCream,
        JokerKind::DNA,
        JokerKind::Splash,
        JokerKind::Blue,
        JokerKind::SixthSense,
        JokerKind::Constellation,
        JokerKind::Hiker,
        JokerKind::Faceless,
        JokerKind::Green,
        JokerKind::Superposition,
        JokerKind::ToDoList,
        JokerKind::Cavendish,
        JokerKind::CardSharp,
        JokerKind::RedCard,
        JokerKind::Madness,
        JokerKind::SquareJoker,
        JokerKind::Seance,
        JokerKind::RiffRaff,
        JokerKind::Vampire,
        JokerKind::Shortcut,
        JokerKind::Hologram,
        JokerKind::Vagabond,
        JokerKind::Baron,
        JokerKind::Cloud9,
        JokerKind::Rocket,
        JokerKind::Obelisk,
        JokerKind::MidasMask,
        JokerKind::Luchador,
        JokerKind::Photograph,
        JokerKind::GiftCard,
        JokerKind::TurtleBean,
        JokerKind::Erosion,
        JokerKind::ReservedParking,
        JokerKind::MailInRebate,
        JokerKind::ToTheMoon,
        JokerKind::Hallucination,
        JokerKind::FortuneTeller,
        JokerKind::Juggler,
        JokerKind::Drunkard,
        JokerKind::Stone,
        JokerKind::Golden,
        JokerKind::LuckyCat,
        JokerKind::BaseballCard,
        JokerKind::Bull,
        JokerKind::DietCola,
        JokerKind::TradingCard,
        JokerKind::FlashCard,
        JokerKind::Popcorn,
        JokerKind::SpareTrousers,
        JokerKind::Ancient,
        JokerKind::Ramen,
        JokerKind::WalkieTalkie,
        JokerKind::Seltzer,
        JokerKind::Castle,
        JokerKind::SmileyFace,
        JokerKind::Campfire,
        JokerKind::GoldenTicket,
        JokerKind::MrBones,
        JokerKind::Acrobat,
        JokerKind::SockAndBuskin,
        JokerKind::Swashbuckler,
        JokerKind::Troubadour,
        JokerKind::Certificate,
        JokerKind::Smeared,
        JokerKind::Throwback,
        JokerKind::HangingChad,
        JokerKind::RoughGem,
        JokerKind::Bloodstone,
        JokerKind::Arrowhead,
        JokerKind::OnyxAgate,
        JokerKind::Glass,
        JokerKind::Showman,
        JokerKind::FlowerPot,
        JokerKind::Blueprint,
        JokerKind::Wee,
        JokerKind::MerryAndy,
        JokerKind::OopsAll6s,
        JokerKind::Idol,
        JokerKind::SeeingDouble,
        JokerKind::Matador,
        JokerKind::HitTheRoad,
        JokerKind::Duo,
        JokerKind::Trio,
        JokerKind::Family,
        JokerKind::Order,
        JokerKind::Tribe,
        JokerKind::Stuntman,
        JokerKind::Invisible,
        JokerKind::Brainstorm,
        JokerKind::Satellite,
        JokerKind::ShootTheMoon,
        JokerKind::DriversLicense,
        JokerKind::Cartomancer,
        JokerKind::Astronomer,
        JokerKind::BurntJoker,
        JokerKind::Bootstraps,
        JokerKind::Canio,
        JokerKind::Triboulet,
        JokerKind::Yorick,
        JokerKind::Chicot,
        JokerKind::Perkeo,
    ];
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(crate) enum JokerEdition {
    None = 0,
    Foil = 1,
    Holographic = 2,
    Polychrome = 3,
    Negative = 4,
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(crate) enum CopyType {
    Right = 1,
    LeftMost = 2,
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(crate) enum JokerRarity {
    Common = 0,
    Uncommon = 1,
    Rare = 2,
    Legendary = 3,
}

/// Passive rules supplied by the currently owned, non-debuffed Jokers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct JokerModifiers {
    pub(crate) all_faces: bool,
    pub(crate) splash: bool,
    pub(crate) straight_gaps: bool,
    pub(crate) four_fingers: bool,
    pub(crate) smeared_suits: bool,
    pub(crate) showman: bool,
    pub(crate) free_planets: bool,
    pub(crate) disable_boss: bool,
    pub(crate) probability_multiplier: f32,
    pub(crate) hand_size_bonus: u16,
    pub(crate) hand_size_reduction: u16,
    pub(crate) hands_modifier: i16,
    pub(crate) discards_modifier: i16,
    pub(crate) credit_limit: i16,
    pub(crate) free_rerolls: usize,
}

impl Default for JokerModifiers {
    fn default() -> Self {
        Self {
            all_faces: false,
            splash: false,
            straight_gaps: false,
            four_fingers: false,
            smeared_suits: false,
            showman: false,
            free_planets: false,
            disable_boss: false,
            probability_multiplier: 1.0,
            hand_size_bonus: 0,
            hand_size_reduction: 0,
            hands_modifier: 0,
            discards_modifier: 0,
            credit_limit: 0,
            free_rerolls: 0,
        }
    }
}

impl JokerModifiers {
    pub(crate) fn is_face(self, card: &crate::core::card::Card) -> bool {
        self.is_face_id(card.id())
    }

    pub(crate) fn is_face_id(self, id: u16) -> bool {
        self.all_faces
            || (Card::get_enhancement(&id) != crate::core::enums::Enhancement::Stone as u16
                && crate::core::enums::Rank::is_face_card(Card::get_rank(&id)))
    }

    pub(crate) fn card_has_suit(
        self,
        card: &crate::core::card::Card,
        required: crate::core::enums::Suit,
    ) -> bool {
        use crate::core::enums::Enhancement;
        !card.is_debuffed()
            && card.enhancement() != Enhancement::Stone as u16
            && (card.enhancement() == Enhancement::Wild as u16
                || self.suits_match(card.suit(), required as u16))
    }

    // Hand-wide suit checks retain a debuffed card's printed suit, but not its Wild effect.
    pub(crate) fn card_has_flush_suit(
        self,
        id: u16,
        debuffed: bool,
        required: crate::core::enums::Suit,
    ) -> bool {
        use crate::core::enums::Enhancement;
        Card::get_enhancement(&id) != Enhancement::Stone as u16
            && ((Card::get_enhancement(&id) == Enhancement::Wild as u16 && !debuffed)
                || self.suits_match(Card::get_suit(&id), required as u16))
    }

    pub(crate) fn suits_match(self, actual: u16, required: u16) -> bool {
        actual == required || (self.smeared_suits && (actual / 2 == required / 2))
    }
}

impl JokerKind {
    pub(crate) fn eternal_compatible(self) -> bool {
        !matches!(
            self,
            Self::GrosMichel
                | Self::IceCream
                | Self::Cavendish
                | Self::Luchador
                | Self::TurtleBean
                | Self::DietCola
                | Self::Popcorn
                | Self::Ramen
                | Self::Seltzer
                | Self::MrBones
                | Self::Invisible
        )
    }

    pub(crate) fn perishable_compatible(self) -> bool {
        !matches!(
            self,
            Self::CeremonialDagger
                | Self::RideTheBus
                | Self::Runner
                | Self::Constellation
                | Self::Green
                | Self::RedCard
                | Self::Madness
                | Self::SquareJoker
                | Self::Vampire
                | Self::Hologram
                | Self::Rocket
                | Self::Obelisk
                | Self::LuckyCat
                | Self::FlashCard
                | Self::SpareTrousers
                | Self::Castle
                | Self::Glass
                | Self::Wee
        )
    }
}
