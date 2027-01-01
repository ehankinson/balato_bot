use crate::core::{blind::BlindKind, enums::Stakes};

pub(crate) const ANTE_SCORES: [[[f64; 3]; 8]; 3] = [
    // Easy: White / Red
    [
        [300.0, 450.0, 600.0],
        [800.0, 1_200.0, 1_600.0],
        [2_000.0, 3_000.0, 4_000.0],
        [5_000.0, 7_500.0, 10_000.0],
        [11_000.0, 16_500.0, 22_000.0],
        [20_000.0, 30_000.0, 40_000.0],
        [35_000.0, 52_500.0, 70_000.0],
        [50_000.0, 75_000.0, 100_000.0],
    ],
    // Medium: Green / Black / Blue
    [
        [300.0, 450.0, 600.0],
        [900.0, 1_350.0, 1_800.0],
        [2_600.0, 3_900.0, 5_200.0],
        [8_000.0, 12_000.0, 16_000.0],
        [20_000.0, 30_000.0, 40_000.0],
        [36_000.0, 54_000.0, 72_000.0],
        [60_000.0, 90_000.0, 120_000.0],
        [100_000.0, 150_000.0, 200_000.0],
    ],
    // Hard: Purple / Orange / Gold
    [
        [300.0, 450.0, 600.0],
        [1_000.0, 1_500.0, 2_000.0],
        [3_200.0, 4_800.0, 6_400.0],
        [9_000.0, 13_500.0, 18_000.0],
        [25_000.0, 37_500.0, 50_000.0],
        [60_000.0, 90_000.0, 120_000.0],
        [110_000.0, 165_000.0, 220_000.0],
        [200_000.0, 300_000.0, 400_000.0],
    ],
];

pub(crate) fn endless_ante_stakes(stake: Stakes, ante: u8) -> [f64; 3] {
    assert!(ante > 8, "endless ante_stakes requires ante > 8");

    let difficulty = match stake {
        Stakes::White | Stakes::Red => 50_000.0,
        Stakes::Green | Stakes::Black | Stakes::Blue => 100_000.0,
        _ => 200_000.0,
    };

    let d = (ante - 8) as f64;

    let true_score = difficulty * (1.6 + (0.75 * d).powf(1.0 + 0.2 * d)).powf(d);
    let digits = true_score.log10().floor();
    let z = 10.0f64.powf(digits - 1.0f64);

    let base_score = (true_score / z).floor() * z;

    [base_score, base_score * 1.5, base_score * 2.0]
}

pub(crate) fn score_requirements(stake: Stakes, ante: u8, kind: BlindKind) -> f64 {
    let ante = ante.max(1);

    let scores = if ante <= 8 {
        ANTE_SCORES[stake.difficulty_index()][ante as usize - 1]
    } else {
        endless_ante_stakes(stake, ante)
    };

    match kind {
        BlindKind::Small => scores[0],
        BlindKind::Big => scores[1],
        BlindKind::Boss(_) => scores[2],
    }
}

impl Stakes {
    const fn difficulty_index(self) -> usize {
        match self {
            Stakes::White | Stakes::Red => 0,
            Stakes::Green | Stakes::Black | Stakes::Blue => 1,
            Stakes::Purple | Stakes::Orange | Stakes::Gold => 2,
        }
    }
}
