use crate::card_set::CardSet;
use crate::game_state::GameState;
use crate::trick::PlayerIndex;
use crate::types::{Card, Rank, Suit};

pub const FEATURE_COUNT: usize = 35;

pub const FEATURE_NAMES: [&str; FEATURE_COUNT] = [
    "ai_points_taken",
    "opp_max_points",
    "opp_total_points",
    "hearts_remaining",
    "ai_has_qs",
    "ai_has_qs_exposed",
    "ai_has_qs_protected",
    "ai_has_as",
    "ai_has_ks",
    "qs_already_played",
    "ai_spade_count",
    "ai_heart_count",
    "ai_top_hearts",
    "ai_void_hearts",
    "hearts_in_play",
    "ai_void_count",
    "ai_top_card_count",
    "ai_top2_card_count",
    "opp_void_count",
    "ai_longest_suit",
    "ai_shortest_nonvoid_suit",
    "ai_has_lead",
    "ai_has_qs_x_opp_voids",
    "ai_has_as_x_qs_in_play",
    "ai_has_ks_x_qs_in_play",
    "ai_top_cards_x_hearts_remaining",
    "ai_has_lead_x_top_card_count",
    "ai_took_all_penalties",
    "opp_took_all_penalties",
    "qs_holder_other_spades",
    "qs_holder_void_count",
    "ai_can_lead_spades",
    "ai_safe_card_count",
    "ai_low_hearts",
    "ai_can_lead_spades_x_qs_exposed",
];

/// Trained weights — Linear regression on 5K samples, moon-filtered (R²=0.59).
/// Layout: [bias, weight_0, weight_1, ..., weight_34]
pub const EVAL_WEIGHTS: [f64; FEATURE_COUNT + 1] = [
    // bias
    3.769723527,
    // ai_points_taken
    0.7732272385,
    // opp_max_points
    -0.461373021,
    // opp_total_points
    0.21282395,
    // hearts_remaining
    0.3102060694,
    // ai_has_qs
    -4.761513299,
    // ai_has_qs_exposed
    1.250310821,
    // ai_has_qs_protected
    -2.400879675,
    // ai_has_as
    0.3665100458,
    // ai_has_ks
    0.3661292768,
    // qs_already_played
    -3.670011431,
    // ai_spade_count
    -0.7332578206,
    // ai_heart_count
    -0.3378681545,
    // ai_top_hearts
    0.8510265464,
    // ai_void_hearts
    -1.069901413,
    // hearts_in_play
    0.3102060694,
    // ai_void_count
    -0.3872880774,
    // ai_top_card_count
    0.1570520582,
    // ai_top2_card_count
    0.8316770731,
    // opp_void_count
    0.2209407499,
    // ai_longest_suit
    -0.316643926,
    // ai_shortest_nonvoid_suit
    0.2420030226,
    // ai_has_lead
    3.769723527,
    // ai_has_qs_x_opp_voids
    1.005612673,
    // ai_has_as_x_qs_in_play
    1.560197504,
    // ai_has_ks_x_qs_in_play
    0.4790611066,
    // ai_top_cards_x_hearts_remaining
    -0.07825839852,
    // ai_has_lead_x_top_card_count
    0.1570520582,
    // ai_took_all_penalties
    -1.02730656,
    // opp_took_all_penalties
    0.07350231865,
    // qs_holder_other_spades
    0.7077678917,
    // qs_holder_void_count
    0.07320604223,
    // ai_can_lead_spades
    0.5458686839,
    // ai_safe_card_count
    -0.887002618,
    // ai_low_hearts
    -0.9420422559,
    // ai_can_lead_spades_x_qs_exposed
    -3.569085906,
];

/// Extract all 35 features from a game state for the given AI player.
pub fn extract_features(state: &GameState, ai_player: PlayerIndex) -> [f64; FEATURE_COUNT] {
    let ai = ai_player.index();
    let ai_hand = state.hands[ai];

    let qs = Card::new(Suit::Spades, Rank::Queen);
    let as_card = Card::new(Suit::Spades, Rank::Ace);
    let ks = Card::new(Suit::Spades, Rank::King);

    // ── Basic points ────────────────────────────────────────────────────
    let ai_points_taken = state.points_taken[ai] as f64;

    let mut opp_max_points = 0i32;
    let mut opp_total_points = 0i32;
    for p in PlayerIndex::all() {
        if p == ai_player {
            continue;
        }
        let pts = state.points_taken[p.index()];
        opp_total_points += pts;
        if pts > opp_max_points {
            opp_max_points = pts;
        }
    }

    // ── Cards remaining across all hands ────────────────────────────────
    let all_remaining = state.hands[0] | state.hands[1] | state.hands[2] | state.hands[3];
    let hearts_remaining = all_remaining.cards_of_suit(Suit::Hearts).count() as f64;

    // ── Queen of Spades features ────────────────────────────────────────
    let has_qs = ai_hand.contains(qs);
    let ai_spade_count_raw =
        ai_hand.cards_of_suit(Suit::Spades).count() as i32 - has_qs as i32;
    let ai_has_qs = has_qs as i32 as f64;
    let ai_has_qs_exposed = (has_qs && ai_spade_count_raw <= 2) as i32 as f64;
    let ai_has_qs_protected = (has_qs && ai_spade_count_raw >= 4) as i32 as f64;
    let ai_has_as = ai_hand.contains(as_card) as i32 as f64;
    let ai_has_ks = ai_hand.contains(ks) as i32 as f64;
    let qs_played = state.cards_played.contains(qs);
    let qs_already_played = qs_played as i32 as f64;
    let ai_spade_count = ai_spade_count_raw as f64;

    // ── Heart exposure ──────────────────────────────────────────────────
    let ai_hearts = ai_hand.cards_of_suit(Suit::Hearts);
    let ai_heart_count = ai_hearts.count() as f64;
    let opp_hearts = all_remaining.cards_of_suit(Suit::Hearts) - ai_hearts;
    let ai_top_hearts = if opp_hearts.is_empty() {
        ai_hearts.count() as f64
    } else {
        let opp_max_heart_rank = opp_hearts.cards().map(|c| c.rank()).max().unwrap();
        ai_hearts
            .cards()
            .filter(|c| c.rank() > opp_max_heart_rank)
            .count() as f64
    };
    let ai_void_hearts = ai_hearts.is_empty() as i32 as f64;
    let hearts_in_play = hearts_remaining;

    // ── Suit control ────────────────────────────────────────────────────
    let mut ai_void_count = 0u32;
    let mut ai_longest_suit = 0u32;
    let mut ai_shortest_nonvoid = u32::MAX;
    for suit in Suit::ALL {
        let count = ai_hand.cards_of_suit(suit).count();
        if count == 0 {
            ai_void_count += 1;
        } else {
            if count > ai_longest_suit {
                ai_longest_suit = count;
            }
            if count < ai_shortest_nonvoid {
                ai_shortest_nonvoid = count;
            }
        }
    }
    if ai_shortest_nonvoid == u32::MAX {
        ai_shortest_nonvoid = 0;
    }

    let mut ai_top_card_count = 0u32;
    let mut ai_top2_card_count = 0u32;
    for suit in Suit::ALL {
        let suit_remaining = all_remaining.cards_of_suit(suit);
        if suit_remaining.is_empty() {
            continue;
        }
        // cards() iterates low→high, so track the last two seen
        let mut highest = None;
        let mut second_highest = None;
        for card in suit_remaining.cards() {
            second_highest = highest;
            highest = Some(card);
        }
        if let Some(h) = highest {
            if ai_hand.contains(h) {
                ai_top_card_count += 1;
                ai_top2_card_count += 1;
            } else if let Some(sh) = second_highest {
                if ai_hand.contains(sh) {
                    ai_top2_card_count += 1;
                }
            }
        }
    }

    let mut opp_void_count = 0u32;
    for p in PlayerIndex::all() {
        if p == ai_player {
            continue;
        }
        for suit in Suit::ALL {
            if !state.hands[p.index()].has_suit(suit) {
                opp_void_count += 1;
            }
        }
    }

    let ai_has_lead = (state.current_player == ai_player) as i32 as f64;

    // ── Interaction terms ───────────────────────────────────────────────
    let ai_has_qs_x_opp_voids = ai_has_qs * opp_void_count as f64;
    let ai_has_as_x_qs_in_play = ai_has_as * (1.0 - qs_already_played);
    let ai_has_ks_x_qs_in_play = ai_has_ks * (1.0 - qs_already_played);
    let ai_top_cards_x_hearts_remaining = ai_top_card_count as f64 * hearts_remaining;
    let ai_has_lead_x_top_card_count = ai_has_lead * ai_top_card_count as f64;

    // ── Moon indicators ─────────────────────────────────────────────────
    let ai_took_all_penalties = state.could_shoot_moon(ai_player) as i32 as f64;
    let opp_took_all_penalties = PlayerIndex::all()
        .iter()
        .any(|&p| p != ai_player && state.could_shoot_moon(p)) as i32 as f64;

    // ── Q♠ holder analysis ──────────────────────────────────────────────
    let (qs_holder_other_spades, qs_holder_void_count) = if qs_played {
        (0.0, 0.0)
    } else {
        // Find who holds Q♠
        let mut holder_other_spades = 0.0;
        let mut holder_voids = 0.0;
        for p in PlayerIndex::all() {
            if state.hands[p.index()].contains(qs) {
                let spades = state.hands[p.index()].cards_of_suit(Suit::Spades).count();
                holder_other_spades = (spades - 1) as f64; // exclude Q♠ itself
                holder_voids = Suit::ALL
                    .iter()
                    .filter(|&&s| !state.hands[p.index()].has_suit(s))
                    .count() as f64;
                break;
            }
        }
        (holder_other_spades, holder_voids)
    };

    // ── AI can lead spades ──────────────────────────────────────────────
    let ai_can_lead_spades = (state.current_player == ai_player
        && ai_hand.has_suit(Suit::Spades)
        && !ai_hand.contains(qs)) as i32 as f64;

    // ── Safe card count (cards guaranteed to lose) ──────────────────────
    let mut ai_safe_card_count = 0u32;
    let opp_combined = {
        let mut combined = CardSet::empty();
        for p in PlayerIndex::all() {
            if p != ai_player {
                combined = combined | state.hands[p.index()];
            }
        }
        combined
    };
    for suit in Suit::ALL {
        let opp_suit = opp_combined.cards_of_suit(suit);
        if opp_suit.is_empty() {
            // No opponents have this suit — AI's cards would win, not safe
            continue;
        }
        // Find the minimum opponent rank in this suit
        let opp_min_rank = opp_suit.cards().next().unwrap().rank(); // cards() iterates low→high
        for card in ai_hand.cards_of_suit(suit).cards() {
            if card.rank() < opp_min_rank {
                ai_safe_card_count += 1;
            }
        }
    }

    // ── Low hearts (safe hearts specifically) ───────────────────────────
    let ai_low_hearts = if opp_hearts.is_empty() {
        0.0
    } else {
        let opp_min_heart_rank = opp_hearts.cards().next().unwrap().rank();
        ai_hearts
            .cards()
            .filter(|c| c.rank() < opp_min_heart_rank)
            .count() as f64
    };

    // ── Interaction: AI can lead spades × Q♠ holder exposed ─────────────
    let qs_holder_exposed = (!qs_played && qs_holder_other_spades == 0.0) as i32 as f64;
    let ai_can_lead_spades_x_qs_exposed = ai_can_lead_spades * qs_holder_exposed;

    [
        ai_points_taken,                   // 0
        opp_max_points as f64,             // 1
        opp_total_points as f64,           // 2
        hearts_remaining,                  // 3
        ai_has_qs,                         // 4
        ai_has_qs_exposed,                 // 5
        ai_has_qs_protected,               // 6
        ai_has_as,                         // 7
        ai_has_ks,                         // 8
        qs_already_played,                 // 9
        ai_spade_count,                    // 10
        ai_heart_count,                    // 11
        ai_top_hearts,                     // 12
        ai_void_hearts,                    // 13
        hearts_in_play,                    // 14
        ai_void_count as f64,              // 15
        ai_top_card_count as f64,          // 16
        ai_top2_card_count as f64,         // 17
        opp_void_count as f64,             // 18
        ai_longest_suit as f64,            // 19
        ai_shortest_nonvoid as f64,        // 20
        ai_has_lead,                       // 21
        ai_has_qs_x_opp_voids,            // 22
        ai_has_as_x_qs_in_play,           // 23
        ai_has_ks_x_qs_in_play,           // 24
        ai_top_cards_x_hearts_remaining,  // 25
        ai_has_lead_x_top_card_count,     // 26
        ai_took_all_penalties,             // 27
        opp_took_all_penalties,            // 28
        qs_holder_other_spades,            // 29
        qs_holder_void_count,              // 30
        ai_can_lead_spades,                // 31
        ai_safe_card_count as f64,         // 32
        ai_low_hearts,                     // 33
        ai_can_lead_spades_x_qs_exposed,  // 34
    ]
}

// (drop training info: zeroed feature indices (21, 26))
// Combinatorial Ridge (alpha=100.0) trained on full filtered 20K data.
// Base features = 35, pairwise products = 529, total = 564.
// Train R^2 (no holdout): 0.6420

pub const COMBO_BIAS: f64 = 21.73351267;

pub const COMBO_BASE_WEIGHTS: [f64; 35] = [
    0.2248843324,  // ai_points_taken
    -0.04041390027,  // opp_max_points
    -0.1506859445,  // opp_total_points
    -0.1830513385,  // hearts_remaining
    -0.0671787564,  // ai_has_qs
    0.02905376627,  // ai_has_qs_exposed
    0.1518584899,  // ai_has_qs_protected
    0.02632443499,  // ai_has_as
    0.03301906653,  // ai_has_ks
    -0.008373303895,  // qs_already_played
    -0.9882660579,  // ai_spade_count
    0.2351623813,  // ai_heart_count
    0.3114029791,  // ai_top_hearts
    -0.1909813994,  // ai_void_hearts
    -0.1830513385,  // hearts_in_play
    -0.3980280264,  // ai_void_count
    0.02638733126,  // ai_top_card_count
    0.3701364935,  // ai_top2_card_count
    -0.05617847082,  // opp_void_count
    -0.5268663847,  // ai_longest_suit
    -0.2440097208,  // ai_shortest_nonvoid_suit
    0.0,  // ai_has_lead
    0.02108630283,  // ai_has_qs_x_opp_voids
    0.05981544084,  // ai_has_as_x_qs_in_play
    0.06212178208,  // ai_has_ks_x_qs_in_play
    0.01878478112,  // ai_top_cards_x_hearts_remaining
    0.02638733126,  // ai_has_lead_x_top_card_count
    0.2798742689,  // ai_took_all_penalties
    0.2184506852,  // opp_took_all_penalties
    0.02253416499,  // qs_holder_other_spades
    0.02405954821,  // qs_holder_void_count
    -0.2935431084,  // ai_can_lead_spades
    -0.5384086209,  // ai_safe_card_count
    -0.5193897392,  // ai_low_hearts
    -0.08485679475,  // ai_can_lead_spades_x_qs_exposed
];

pub const COMBO_PAIR_WEIGHTS: &[(usize, usize, f64)] = &[
    (0, 1, 0.01880377607),  // ai_points_taken x opp_max_points
    (0, 2, -0.003724516234),  // ai_points_taken x opp_total_points
    (0, 3, -0.02749585734),  // ai_points_taken x hearts_remaining
    (0, 4, -0.08535735086),  // ai_points_taken x ai_has_qs
    (0, 5, 0.2709251429),  // ai_points_taken x ai_has_qs_exposed
    (0, 7, -0.04937079037),  // ai_points_taken x ai_has_as
    (0, 8, -0.01473075174),  // ai_points_taken x ai_has_ks
    (0, 9, 0.09342811223),  // ai_points_taken x qs_already_played
    (0, 10, 0.09421996559),  // ai_points_taken x ai_spade_count
    (0, 11, -0.02248081755),  // ai_points_taken x ai_heart_count
    (0, 12, 0.1094504207),  // ai_points_taken x ai_top_hearts
    (0, 13, -0.0916250699),  // ai_points_taken x ai_void_hearts
    (0, 14, -0.02749585735),  // ai_points_taken x hearts_in_play
    (0, 15, 0.05485506983),  // ai_points_taken x ai_void_count
    (0, 16, -0.01664582681),  // ai_points_taken x ai_top_card_count
    (0, 17, 0.02894038064),  // ai_points_taken x ai_top2_card_count
    (0, 18, 0.003423107564),  // ai_points_taken x opp_void_count
    (0, 19, -0.02786493812),  // ai_points_taken x ai_longest_suit
    (0, 20, -0.03142970775),  // ai_points_taken x ai_shortest_nonvoid_suit
    (0, 21, 0.2248843324),  // ai_points_taken x ai_has_lead
    (0, 22, 0.01886635864),  // ai_points_taken x ai_has_qs_x_opp_voids
    (0, 23, 0.4745606597),  // ai_points_taken x ai_has_as_x_qs_in_play
    (0, 24, 0.5179479174),  // ai_points_taken x ai_has_ks_x_qs_in_play
    (0, 25, 0.008489000488),  // ai_points_taken x ai_top_cards_x_hearts_remaining
    (0, 26, -0.01664582681),  // ai_points_taken x ai_has_lead_x_top_card_count
    (0, 27, 0.08827350436),  // ai_points_taken x ai_took_all_penalties
    (0, 29, 0.1507865832),  // ai_points_taken x qs_holder_other_spades
    (0, 30, 0.01911734586),  // ai_points_taken x qs_holder_void_count
    (0, 31, -0.006594381128),  // ai_points_taken x ai_can_lead_spades
    (0, 32, 0.003566467447),  // ai_points_taken x ai_safe_card_count
    (0, 33, 0.03623268422),  // ai_points_taken x ai_low_hearts
    (0, 34, -0.3661641235),  // ai_points_taken x ai_can_lead_spades_x_qs_exposed
    (1, 2, 0.01825281842),  // opp_max_points x opp_total_points
    (1, 3, -0.0309521462),  // opp_max_points x hearts_remaining
    (1, 4, -0.1129140463),  // opp_max_points x ai_has_qs
    (1, 5, 0.0283404958),  // opp_max_points x ai_has_qs_exposed
    (1, 7, 0.005048600898),  // opp_max_points x ai_has_as
    (1, 8, -0.07973342941),  // opp_max_points x ai_has_ks
    (1, 9, 0.04088347322),  // opp_max_points x qs_already_played
    (1, 10, 0.02736275634),  // opp_max_points x ai_spade_count
    (1, 11, 0.05062181783),  // opp_max_points x ai_heart_count
    (1, 12, 0.02066390419),  // opp_max_points x ai_top_hearts
    (1, 13, -0.01376152614),  // opp_max_points x ai_void_hearts
    (1, 14, -0.0309521462),  // opp_max_points x hearts_in_play
    (1, 15, 0.0642694671),  // opp_max_points x ai_void_count
    (1, 16, 0.04982833897),  // opp_max_points x ai_top_card_count
    (1, 17, 0.05555654532),  // opp_max_points x ai_top2_card_count
    (1, 18, 0.04166720559),  // opp_max_points x opp_void_count
    (1, 19, -0.06671476205),  // opp_max_points x ai_longest_suit
    (1, 20, -0.0005792705745),  // opp_max_points x ai_shortest_nonvoid_suit
    (1, 21, -0.04041390027),  // opp_max_points x ai_has_lead
    (1, 22, 0.0779044462),  // opp_max_points x ai_has_qs_x_opp_voids
    (1, 23, 0.09793357535),  // opp_max_points x ai_has_as_x_qs_in_play
    (1, 24, 0.3030973988),  // opp_max_points x ai_has_ks_x_qs_in_play
    (1, 25, -0.01198781067),  // opp_max_points x ai_top_cards_x_hearts_remaining
    (1, 26, 0.04982833897),  // opp_max_points x ai_has_lead_x_top_card_count
    (1, 28, 0.02673860762),  // opp_max_points x opp_took_all_penalties
    (1, 29, -0.09599875091),  // opp_max_points x qs_holder_other_spades
    (1, 30, 0.06756768757),  // opp_max_points x qs_holder_void_count
    (1, 31, 0.09224929214),  // opp_max_points x ai_can_lead_spades
    (1, 32, -0.08790937656),  // opp_max_points x ai_safe_card_count
    (1, 33, -0.09877274436),  // opp_max_points x ai_low_hearts
    (1, 34, -0.2595578159),  // opp_max_points x ai_can_lead_spades_x_qs_exposed
    (2, 3, 0.0105492967),  // opp_total_points x hearts_remaining
    (2, 4, -0.32523841),  // opp_total_points x ai_has_qs
    (2, 5, 0.09068414637),  // opp_total_points x ai_has_qs_exposed
    (2, 7, -0.05027398224),  // opp_total_points x ai_has_as
    (2, 8, 0.0532184883),  // opp_total_points x ai_has_ks
    (2, 9, -0.49473674),  // opp_total_points x qs_already_played
    (2, 10, 0.06813331988),  // opp_total_points x ai_spade_count
    (2, 11, -0.06965285571),  // opp_total_points x ai_heart_count
    (2, 12, 0.09194546883),  // opp_total_points x ai_top_hearts
    (2, 13, -0.002692239491),  // opp_total_points x ai_void_hearts
    (2, 14, 0.01054929674),  // opp_total_points x hearts_in_play
    (2, 15, -0.03665479356),  // opp_total_points x ai_void_count
    (2, 16, -0.0757367395),  // opp_total_points x ai_top_card_count
    (2, 17, -0.02809227551),  // opp_total_points x ai_top2_card_count
    (2, 18, -0.04611709193),  // opp_total_points x opp_void_count
    (2, 19, 0.03647453623),  // opp_total_points x ai_longest_suit
    (2, 20, -0.03181311352),  // opp_total_points x ai_shortest_nonvoid_suit
    (2, 21, -0.1506859445),  // opp_total_points x ai_has_lead
    (2, 22, 0.1438246007),  // opp_total_points x ai_has_qs_x_opp_voids
    (2, 23, 0.1625037842),  // opp_total_points x ai_has_as_x_qs_in_play
    (2, 24, 0.1788972982),  // opp_total_points x ai_has_ks_x_qs_in_play
    (2, 25, 0.02214726949),  // opp_total_points x ai_top_cards_x_hearts_remaining
    (2, 26, -0.0757367395),  // opp_total_points x ai_has_lead_x_top_card_count
    (2, 28, 0.02673860762),  // opp_total_points x opp_took_all_penalties
    (2, 29, 0.07318974944),  // opp_total_points x qs_holder_other_spades
    (2, 30, 0.2563517485),  // opp_total_points x qs_holder_void_count
    (2, 31, -0.07403195722),  // opp_total_points x ai_can_lead_spades
    (2, 32, 0.08089059169),  // opp_total_points x ai_safe_card_count
    (2, 33, 0.1436334935),  // opp_total_points x ai_low_hearts
    (2, 34, -0.5362538418),  // opp_total_points x ai_can_lead_spades_x_qs_exposed
    (3, 4, -0.4627280724),  // hearts_remaining x ai_has_qs
    (3, 5, 0.01608967228),  // hearts_remaining x ai_has_qs_exposed
    (3, 7, 0.006479351469),  // hearts_remaining x ai_has_as
    (3, 8, 0.01242482625),  // hearts_remaining x ai_has_ks
    (3, 9, 0.1836027265),  // hearts_remaining x qs_already_played
    (3, 10, 0.007945640458),  // hearts_remaining x ai_spade_count
    (3, 11, -0.0009970937679),  // hearts_remaining x ai_heart_count
    (3, 12, 0.003128554324),  // hearts_remaining x ai_top_hearts
    (3, 13, -0.06704525677),  // hearts_remaining x ai_void_hearts
    (3, 14, 0.02411460451),  // hearts_remaining x hearts_in_play
    (3, 15, 0.06285975709),  // hearts_remaining x ai_void_count
    (3, 16, 0.01878478112),  // hearts_remaining x ai_top_card_count
    (3, 17, 0.00213796605),  // hearts_remaining x ai_top2_card_count
    (3, 18, 0.02917676992),  // hearts_remaining x opp_void_count
    (3, 19, -0.003396365537),  // hearts_remaining x ai_longest_suit
    (3, 20, 0.01035762028),  // hearts_remaining x ai_shortest_nonvoid_suit
    (3, 21, -0.1830513385),  // hearts_remaining x ai_has_lead
    (3, 22, 0.1114309775),  // hearts_remaining x ai_has_qs_x_opp_voids
    (3, 23, 0.140536287),  // hearts_remaining x ai_has_as_x_qs_in_play
    (3, 24, 0.1107379514),  // hearts_remaining x ai_has_ks_x_qs_in_play
    (3, 25, -0.005981043354),  // hearts_remaining x ai_top_cards_x_hearts_remaining
    (3, 26, 0.01878478112),  // hearts_remaining x ai_has_lead_x_top_card_count
    (3, 27, -0.05307625349),  // hearts_remaining x ai_took_all_penalties
    (3, 28, -0.07630362902),  // hearts_remaining x opp_took_all_penalties
    (3, 29, 0.06896781227),  // hearts_remaining x qs_holder_other_spades
    (3, 30, 0.03730503236),  // hearts_remaining x qs_holder_void_count
    (3, 31, 0.01801170098),  // hearts_remaining x ai_can_lead_spades
    (3, 32, 0.009718812167),  // hearts_remaining x ai_safe_card_count
    (3, 33, -0.07944485503),  // hearts_remaining x ai_low_hearts
    (3, 34, -0.2007203664),  // hearts_remaining x ai_can_lead_spades_x_qs_exposed
    (4, 5, 0.02905376627),  // ai_has_qs x ai_has_qs_exposed
    (4, 7, -0.2272855416),  // ai_has_qs x ai_has_as
    (4, 8, 0.1499887438),  // ai_has_qs x ai_has_ks
    (4, 10, -0.227451366),  // ai_has_qs x ai_spade_count
    (4, 11, 0.2580516937),  // ai_has_qs x ai_heart_count
    (4, 12, -0.1798961206),  // ai_has_qs x ai_top_hearts
    (4, 14, -0.4627280724),  // ai_has_qs x hearts_in_play
    (4, 15, -0.009170764172),  // ai_has_qs x ai_void_count
    (4, 16, 0.01802229111),  // ai_has_qs x ai_top_card_count
    (4, 17, 0.01852628319),  // ai_has_qs x ai_top2_card_count
    (4, 18, 0.02108630283),  // ai_has_qs x opp_void_count
    (4, 19, 0.02541732923),  // ai_has_qs x ai_longest_suit
    (4, 20, -0.2074510691),  // ai_has_qs x ai_shortest_nonvoid_suit
    (4, 21, -0.0671787564),  // ai_has_qs x ai_has_lead
    (4, 22, 0.02108630283),  // ai_has_qs x ai_has_qs_x_opp_voids
    (4, 23, -0.2272855416),  // ai_has_qs x ai_has_as_x_qs_in_play
    (4, 24, 0.1499887438),  // ai_has_qs x ai_has_ks_x_qs_in_play
    (4, 25, 0.1386666267),  // ai_has_qs x ai_top_cards_x_hearts_remaining
    (4, 26, 0.01802229111),  // ai_has_qs x ai_has_lead_x_top_card_count
    (4, 27, -0.06450005683),  // ai_has_qs x ai_took_all_penalties
    (4, 28, -0.08029629956),  // ai_has_qs x opp_took_all_penalties
    (4, 29, -0.227451366),  // ai_has_qs x qs_holder_other_spades
    (4, 30, -0.009170764172),  // ai_has_qs x qs_holder_void_count
    (4, 32, 0.3790243491),  // ai_has_qs x ai_safe_card_count
    (4, 33, 0.1167326962),  // ai_has_qs x ai_low_hearts
    (5, 7, -0.2655218639),  // ai_has_qs_exposed x ai_has_as
    (5, 8, -0.1909624074),  // ai_has_qs_exposed x ai_has_ks
    (5, 10, -0.0826976118),  // ai_has_qs_exposed x ai_spade_count
    (5, 11, -0.3856821745),  // ai_has_qs_exposed x ai_heart_count
    (5, 12, 0.5170401485),  // ai_has_qs_exposed x ai_top_hearts
    (5, 14, 0.01608967228),  // ai_has_qs_exposed x hearts_in_play
    (5, 15, 0.02752920386),  // ai_has_qs_exposed x ai_void_count
    (5, 16, 0.02971170534),  // ai_has_qs_exposed x ai_top_card_count
    (5, 17, 0.1428747711),  // ai_has_qs_exposed x ai_top2_card_count
    (5, 18, -0.2496308175),  // ai_has_qs_exposed x opp_void_count
    (5, 19, 0.2664036061),  // ai_has_qs_exposed x ai_longest_suit
    (5, 20, 0.2862756728),  // ai_has_qs_exposed x ai_shortest_nonvoid_suit
    (5, 21, 0.02905376627),  // ai_has_qs_exposed x ai_has_lead
    (5, 22, -0.2496308175),  // ai_has_qs_exposed x ai_has_qs_x_opp_voids
    (5, 23, -0.2655218639),  // ai_has_qs_exposed x ai_has_as_x_qs_in_play
    (5, 24, -0.1909624074),  // ai_has_qs_exposed x ai_has_ks_x_qs_in_play
    (5, 25, 0.0365215398),  // ai_has_qs_exposed x ai_top_cards_x_hearts_remaining
    (5, 26, 0.02971170534),  // ai_has_qs_exposed x ai_has_lead_x_top_card_count
    (5, 27, -0.2829319399),  // ai_has_qs_exposed x ai_took_all_penalties
    (5, 28, 0.03313711909),  // ai_has_qs_exposed x opp_took_all_penalties
    (5, 29, -0.0826976118),  // ai_has_qs_exposed x qs_holder_other_spades
    (5, 30, 0.02752920386),  // ai_has_qs_exposed x qs_holder_void_count
    (5, 32, 0.3979327669),  // ai_has_qs_exposed x ai_safe_card_count
    (5, 33, 0.5619219239),  // ai_has_qs_exposed x ai_low_hearts
    (7, 8, 0.3211561627),  // ai_has_as x ai_has_ks
    (7, 9, -0.03349100585),  // ai_has_as x qs_already_played
    (7, 10, -0.1458171489),  // ai_has_as x ai_spade_count
    (7, 11, -0.05977944876),  // ai_has_as x ai_heart_count
    (7, 12, 0.05390430018),  // ai_has_as x ai_top_hearts
    (7, 13, -0.1097398193),  // ai_has_as x ai_void_hearts
    (7, 14, 0.006479351468),  // ai_has_as x hearts_in_play
    (7, 15, 0.08712264219),  // ai_has_as x ai_void_count
    (7, 16, 0.0594525415),  // ai_has_as x ai_top_card_count
    (7, 17, 0.1637509365),  // ai_has_as x ai_top2_card_count
    (7, 18, 0.1141789525),  // ai_has_as x opp_void_count
    (7, 19, -0.002984265752),  // ai_has_as x ai_longest_suit
    (7, 20, 0.150377608),  // ai_has_as x ai_shortest_nonvoid_suit
    (7, 21, 0.02632443499),  // ai_has_as x ai_has_lead
    (7, 22, -0.1683225011),  // ai_has_as x ai_has_qs_x_opp_voids
    (7, 23, 0.05981544084),  // ai_has_as x ai_has_as_x_qs_in_play
    (7, 24, 0.2613546284),  // ai_has_as x ai_has_ks_x_qs_in_play
    (7, 25, -0.01987324781),  // ai_has_as x ai_top_cards_x_hearts_remaining
    (7, 26, 0.0594525415),  // ai_has_as x ai_has_lead_x_top_card_count
    (7, 27, -0.2130771558),  // ai_has_as x ai_took_all_penalties
    (7, 28, -0.1127222943),  // ai_has_as x opp_took_all_penalties
    (7, 29, -0.1966134311),  // ai_has_as x qs_holder_other_spades
    (7, 30, -0.5354993777),  // ai_has_as x qs_holder_void_count
    (7, 31, 0.2536099766),  // ai_has_as x ai_can_lead_spades
    (7, 32, -0.04975188002),  // ai_has_as x ai_safe_card_count
    (7, 33, 0.04747003442),  // ai_has_as x ai_low_hearts
    (7, 34, 0.1538947459),  // ai_has_as x ai_can_lead_spades_x_qs_exposed
    (8, 9, -0.02910271555),  // ai_has_ks x qs_already_played
    (8, 10, -0.1122555075),  // ai_has_ks x ai_spade_count
    (8, 11, 0.01017621904),  // ai_has_ks x ai_heart_count
    (8, 12, -0.00308395577),  // ai_has_ks x ai_top_hearts
    (8, 13, 0.38786831),  // ai_has_ks x ai_void_hearts
    (8, 14, 0.01242482625),  // ai_has_ks x hearts_in_play
    (8, 15, 0.151500016),  // ai_has_ks x ai_void_count
    (8, 16, -0.1789204396),  // ai_has_ks x ai_top_card_count
    (8, 17, 0.008428813169),  // ai_has_ks x ai_top2_card_count
    (8, 18, 0.06169668495),  // ai_has_ks x opp_void_count
    (8, 19, -0.03680159006),  // ai_has_ks x ai_longest_suit
    (8, 20, -0.03765741122),  // ai_has_ks x ai_shortest_nonvoid_suit
    (8, 21, 0.03301906653),  // ai_has_ks x ai_has_lead
    (8, 22, -0.3372138793),  // ai_has_ks x ai_has_qs_x_opp_voids
    (8, 23, 0.2613546284),  // ai_has_ks x ai_has_as_x_qs_in_play
    (8, 24, 0.06212178208),  // ai_has_ks x ai_has_ks_x_qs_in_play
    (8, 25, 0.03796661549),  // ai_has_ks x ai_top_cards_x_hearts_remaining
    (8, 26, -0.1789204396),  // ai_has_ks x ai_has_lead_x_top_card_count
    (8, 27, -0.1969368902),  // ai_has_ks x ai_took_all_penalties
    (8, 28, -0.1133764784),  // ai_has_ks x opp_took_all_penalties
    (8, 29, -0.1623592218),  // ai_has_ks x qs_holder_other_spades
    (8, 30, -0.215765015),  // ai_has_ks x qs_holder_void_count
    (8, 31, -0.1169696773),  // ai_has_ks x ai_can_lead_spades
    (8, 32, -0.05844315717),  // ai_has_ks x ai_safe_card_count
    (8, 33, 0.2750048636),  // ai_has_ks x ai_low_hearts
    (8, 34, 0.2484640956),  // ai_has_ks x ai_can_lead_spades_x_qs_exposed
    (9, 10, 1.001365975),  // qs_already_played x ai_spade_count
    (9, 11, -0.2423262865),  // qs_already_played x ai_heart_count
    (9, 12, -0.2956703295),  // qs_already_played x ai_top_hearts
    (9, 13, 0.1785688943),  // qs_already_played x ai_void_hearts
    (9, 14, 0.1836027265),  // qs_already_played x hearts_in_play
    (9, 15, 0.4042634135),  // qs_already_played x ai_void_count
    (9, 16, -0.03204869935),  // qs_already_played x ai_top_card_count
    (9, 17, -0.3699067957),  // qs_already_played x ai_top2_card_count
    (9, 18, 0.0551386851),  // qs_already_played x opp_void_count
    (9, 19, 0.5272674026),  // qs_already_played x ai_longest_suit
    (9, 20, 0.2399416284),  // qs_already_played x ai_shortest_nonvoid_suit
    (9, 21, -0.008373303894),  // qs_already_played x ai_has_lead
    (9, 25, -0.01688822516),  // qs_already_played x ai_top_cards_x_hearts_remaining
    (9, 26, -0.03204869935),  // qs_already_played x ai_has_lead_x_top_card_count
    (9, 27, -0.2771667881),  // qs_already_played x ai_took_all_penalties
    (9, 28, -0.2222633792),  // qs_already_played x opp_took_all_penalties
    (9, 31, 0.2887265978),  // qs_already_played x ai_can_lead_spades
    (9, 32, 0.5456529187),  // qs_already_played x ai_safe_card_count
    (9, 33, 0.5271144564),  // qs_already_played x ai_low_hearts
    (10, 11, -0.03017919855),  // ai_spade_count x ai_heart_count
    (10, 12, 0.09521581839),  // ai_spade_count x ai_top_hearts
    (10, 13, 0.1045743618),  // ai_spade_count x ai_void_hearts
    (10, 14, 0.007945640459),  // ai_spade_count x hearts_in_play
    (10, 15, -0.09125558038),  // ai_spade_count x ai_void_count
    (10, 16, -0.1407579195),  // ai_spade_count x ai_top_card_count
    (10, 17, -0.2045606691),  // ai_spade_count x ai_top2_card_count
    (10, 18, -0.008259167757),  // ai_spade_count x opp_void_count
    (10, 19, 0.1429898817),  // ai_spade_count x ai_longest_suit
    (10, 20, -0.01974893982),  // ai_spade_count x ai_shortest_nonvoid_suit
    (10, 21, -0.9882660579),  // ai_spade_count x ai_has_lead
    (10, 22, -0.0850639674),  // ai_spade_count x ai_has_qs_x_opp_voids
    (10, 23, -1.195587248),  // ai_spade_count x ai_has_as_x_qs_in_play
    (10, 24, -1.251443499),  // ai_spade_count x ai_has_ks_x_qs_in_play
    (10, 25, 0.03174965774),  // ai_spade_count x ai_top_cards_x_hearts_remaining
    (10, 26, -0.1407579195),  // ai_spade_count x ai_has_lead_x_top_card_count
    (10, 27, 0.1072658648),  // ai_spade_count x ai_took_all_penalties
    (10, 28, 0.1000633605),  // ai_spade_count x opp_took_all_penalties
    (10, 29, 0.4726139569),  // ai_spade_count x qs_holder_other_spades
    (10, 30, 0.1407361216),  // ai_spade_count x qs_holder_void_count
    (10, 31, -0.7608146919),  // ai_spade_count x ai_can_lead_spades
    (10, 32, 0.03438783945),  // ai_spade_count x ai_safe_card_count
    (10, 33, -0.1379530207),  // ai_spade_count x ai_low_hearts
    (10, 34, 0.8307467964),  // ai_spade_count x ai_can_lead_spades_x_qs_exposed
    (11, 12, -0.08014680728),  // ai_heart_count x ai_top_hearts
    (11, 14, -0.0009970937676),  // ai_heart_count x hearts_in_play
    (11, 15, -0.2762157746),  // ai_heart_count x ai_void_count
    (11, 16, -0.3218020377),  // ai_heart_count x ai_top_card_count
    (11, 17, -0.1645962626),  // ai_heart_count x ai_top2_card_count
    (11, 18, -0.04822298658),  // ai_heart_count x opp_void_count
    (11, 19, 0.112456613),  // ai_heart_count x ai_longest_suit
    (11, 20, -0.08325119825),  // ai_heart_count x ai_shortest_nonvoid_suit
    (11, 21, 0.2351623813),  // ai_heart_count x ai_has_lead
    (11, 22, 0.04378578529),  // ai_heart_count x ai_has_qs_x_opp_voids
    (11, 23, 0.1759279949),  // ai_heart_count x ai_has_as_x_qs_in_play
    (11, 24, -0.05347786011),  // ai_heart_count x ai_has_ks_x_qs_in_play
    (11, 25, 0.06068383007),  // ai_heart_count x ai_top_cards_x_hearts_remaining
    (11, 26, -0.3218020377),  // ai_heart_count x ai_has_lead_x_top_card_count
    (11, 27, 0.2175807881),  // ai_heart_count x ai_took_all_penalties
    (11, 28, -0.1320213575),  // ai_heart_count x opp_took_all_penalties
    (11, 29, 0.1869403005),  // ai_heart_count x qs_holder_other_spades
    (11, 30, -0.3280525113),  // ai_heart_count x qs_holder_void_count
    (11, 31, -0.2032398162),  // ai_heart_count x ai_can_lead_spades
    (11, 32, 0.06080051725),  // ai_heart_count x ai_safe_card_count
    (11, 33, 0.1296553575),  // ai_heart_count x ai_low_hearts
    (11, 34, -0.3721677936),  // ai_heart_count x ai_can_lead_spades_x_qs_exposed
    (12, 14, 0.003128554326),  // ai_top_hearts x hearts_in_play
    (12, 15, 0.1156788696),  // ai_top_hearts x ai_void_count
    (12, 16, -0.1700353714),  // ai_top_hearts x ai_top_card_count
    (12, 17, -0.154151386),  // ai_top_hearts x ai_top2_card_count
    (12, 18, 0.1066006869),  // ai_top_hearts x opp_void_count
    (12, 19, -0.2378680556),  // ai_top_hearts x ai_longest_suit
    (12, 20, 0.09920866886),  // ai_top_hearts x ai_shortest_nonvoid_suit
    (12, 21, 0.3114029791),  // ai_top_hearts x ai_has_lead
    (12, 22, -0.1034160733),  // ai_top_hearts x ai_has_qs_x_opp_voids
    (12, 23, 0.114058832),  // ai_top_hearts x ai_has_as_x_qs_in_play
    (12, 24, -0.1416891044),  // ai_top_hearts x ai_has_ks_x_qs_in_play
    (12, 25, 0.03306562213),  // ai_top_hearts x ai_top_cards_x_hearts_remaining
    (12, 26, -0.1700353714),  // ai_top_hearts x ai_has_lead_x_top_card_count
    (12, 27, -0.2793521911),  // ai_top_hearts x ai_took_all_penalties
    (12, 28, -0.2453600797),  // ai_top_hearts x opp_took_all_penalties
    (12, 29, 0.1676059215),  // ai_top_hearts x qs_holder_other_spades
    (12, 30, -0.02152712453),  // ai_top_hearts x qs_holder_void_count
    (12, 31, 0.08127918409),  // ai_top_hearts x ai_can_lead_spades
    (12, 32, 0.04086586813),  // ai_top_hearts x ai_safe_card_count
    (12, 33, -0.4011649204),  // ai_top_hearts x ai_low_hearts
    (12, 34, 0.2848216372),  // ai_top_hearts x ai_can_lead_spades_x_qs_exposed
    (13, 14, -0.06704525677),  // ai_void_hearts x hearts_in_play
    (13, 15, 0.1650948519),  // ai_void_hearts x ai_void_count
    (13, 16, -0.1109854308),  // ai_void_hearts x ai_top_card_count
    (13, 17, -0.1366171846),  // ai_void_hearts x ai_top2_card_count
    (13, 18, -0.09046202361),  // ai_void_hearts x opp_void_count
    (13, 19, 0.1524195817),  // ai_void_hearts x ai_longest_suit
    (13, 20, -0.1452835372),  // ai_void_hearts x ai_shortest_nonvoid_suit
    (13, 21, -0.1909813994),  // ai_void_hearts x ai_has_lead
    (13, 25, 0.01835734836),  // ai_void_hearts x ai_top_cards_x_hearts_remaining
    (13, 26, -0.1109854308),  // ai_void_hearts x ai_has_lead_x_top_card_count
    (13, 29, 0.4563074377),  // ai_void_hearts x qs_holder_other_spades
    (13, 30, -0.002878207266),  // ai_void_hearts x qs_holder_void_count
    (13, 31, 0.1390153666),  // ai_void_hearts x ai_can_lead_spades
    (13, 32, -0.08731920643),  // ai_void_hearts x ai_safe_card_count
    (14, 15, 0.06285975709),  // hearts_in_play x ai_void_count
    (14, 16, 0.01878478112),  // hearts_in_play x ai_top_card_count
    (14, 17, 0.00213796605),  // hearts_in_play x ai_top2_card_count
    (14, 18, 0.02917676992),  // hearts_in_play x opp_void_count
    (14, 19, -0.003396365536),  // hearts_in_play x ai_longest_suit
    (14, 20, 0.01035762028),  // hearts_in_play x ai_shortest_nonvoid_suit
    (14, 21, -0.1830513385),  // hearts_in_play x ai_has_lead
    (14, 22, 0.1114309775),  // hearts_in_play x ai_has_qs_x_opp_voids
    (14, 23, 0.140536287),  // hearts_in_play x ai_has_as_x_qs_in_play
    (14, 24, 0.1107379514),  // hearts_in_play x ai_has_ks_x_qs_in_play
    (14, 25, -0.005981043347),  // hearts_in_play x ai_top_cards_x_hearts_remaining
    (14, 26, 0.01878478112),  // hearts_in_play x ai_has_lead_x_top_card_count
    (14, 27, -0.05307625349),  // hearts_in_play x ai_took_all_penalties
    (14, 28, -0.07630362902),  // hearts_in_play x opp_took_all_penalties
    (14, 29, 0.06896781227),  // hearts_in_play x qs_holder_other_spades
    (14, 30, 0.03730503236),  // hearts_in_play x qs_holder_void_count
    (14, 31, 0.01801170098),  // hearts_in_play x ai_can_lead_spades
    (14, 32, 0.009718812169),  // hearts_in_play x ai_safe_card_count
    (14, 33, -0.07944485503),  // hearts_in_play x ai_low_hearts
    (14, 34, -0.2007203664),  // hearts_in_play x ai_can_lead_spades_x_qs_exposed
    (15, 16, -0.1229666224),  // ai_void_count x ai_top_card_count
    (15, 17, 0.2218113663),  // ai_void_count x ai_top2_card_count
    (15, 18, -0.002295316072),  // ai_void_count x opp_void_count
    (15, 19, -0.03221835411),  // ai_void_count x ai_longest_suit
    (15, 20, -0.05627400393),  // ai_void_count x ai_shortest_nonvoid_suit
    (15, 21, -0.3980280264),  // ai_void_count x ai_has_lead
    (15, 22, -0.1577922658),  // ai_void_count x ai_has_qs_x_opp_voids
    (15, 23, 0.003037683215),  // ai_void_count x ai_has_as_x_qs_in_play
    (15, 24, 0.3971740481),  // ai_void_count x ai_has_ks_x_qs_in_play
    (15, 25, 0.004898536503),  // ai_void_count x ai_top_cards_x_hearts_remaining
    (15, 26, -0.1229666224),  // ai_void_count x ai_has_lead_x_top_card_count
    (15, 27, -0.3648381335),  // ai_void_count x ai_took_all_penalties
    (15, 28, -0.06853049213),  // ai_void_count x opp_took_all_penalties
    (15, 29, 0.1792392704),  // ai_void_count x qs_holder_other_spades
    (15, 30, -0.2519890182),  // ai_void_count x qs_holder_void_count
    (15, 31, -0.2510653576),  // ai_void_count x ai_can_lead_spades
    (15, 32, -0.2460664483),  // ai_void_count x ai_safe_card_count
    (15, 33, 0.2345941915),  // ai_void_count x ai_low_hearts
    (15, 34, 0.1179590507),  // ai_void_count x ai_can_lead_spades_x_qs_exposed
    (16, 17, -0.2007855769),  // ai_top_card_count x ai_top2_card_count
    (16, 18, -0.09119666253),  // ai_top_card_count x opp_void_count
    (16, 19, 0.1566259332),  // ai_top_card_count x ai_longest_suit
    (16, 20, -0.05727213575),  // ai_top_card_count x ai_shortest_nonvoid_suit
    (16, 21, 0.02638733126),  // ai_top_card_count x ai_has_lead
    (16, 22, 0.01251704878),  // ai_top_card_count x ai_has_qs_x_opp_voids
    (16, 23, 0.007128023322),  // ai_top_card_count x ai_has_as_x_qs_in_play
    (16, 24, -0.3627350235),  // ai_top_card_count x ai_has_ks_x_qs_in_play
    (16, 25, -0.01633382903),  // ai_top_card_count x ai_top_cards_x_hearts_remaining
    (16, 26, 0.2846938296),  // ai_top_card_count x ai_has_lead_x_top_card_count
    (16, 27, -0.3124972838),  // ai_top_card_count x ai_took_all_penalties
    (16, 28, -0.03062506576),  // ai_top_card_count x opp_took_all_penalties
    (16, 29, -0.05488665822),  // ai_top_card_count x qs_holder_other_spades
    (16, 30, 0.05862500838),  // ai_top_card_count x qs_holder_void_count
    (16, 31, 0.005887403834),  // ai_top_card_count x ai_can_lead_spades
    (16, 32, -0.03113718673),  // ai_top_card_count x ai_safe_card_count
    (16, 33, -0.07136305008),  // ai_top_card_count x ai_low_hearts
    (16, 34, -0.2687295309),  // ai_top_card_count x ai_can_lead_spades_x_qs_exposed
    (17, 18, 0.04079990861),  // ai_top2_card_count x opp_void_count
    (17, 19, 0.01404340262),  // ai_top2_card_count x ai_longest_suit
    (17, 20, 0.062209899),  // ai_top2_card_count x ai_shortest_nonvoid_suit
    (17, 21, 0.3701364935),  // ai_top2_card_count x ai_has_lead
    (17, 22, 0.1265245522),  // ai_top2_card_count x ai_has_qs_x_opp_voids
    (17, 23, -0.4912866299),  // ai_top2_card_count x ai_has_as_x_qs_in_play
    (17, 24, -0.01165514174),  // ai_top2_card_count x ai_has_ks_x_qs_in_play
    (17, 25, 0.04202800644),  // ai_top2_card_count x ai_top_cards_x_hearts_remaining
    (17, 26, -0.2007855769),  // ai_top2_card_count x ai_has_lead_x_top_card_count
    (17, 27, 0.1586091508),  // ai_top2_card_count x ai_took_all_penalties
    (17, 28, -0.04289269503),  // ai_top2_card_count x opp_took_all_penalties
    (17, 29, 0.009711316645),  // ai_top2_card_count x qs_holder_other_spades
    (17, 30, -0.05322669689),  // ai_top2_card_count x qs_holder_void_count
    (17, 31, 0.3144461533),  // ai_top2_card_count x ai_can_lead_spades
    (17, 32, -0.1089744068),  // ai_top2_card_count x ai_safe_card_count
    (17, 33, -0.1014452285),  // ai_top2_card_count x ai_low_hearts
    (17, 34, 0.2897255408),  // ai_top2_card_count x ai_can_lead_spades_x_qs_exposed
    (18, 19, 0.02237682077),  // opp_void_count x ai_longest_suit
    (18, 20, -0.01315135784),  // opp_void_count x ai_shortest_nonvoid_suit
    (18, 21, -0.05617847082),  // opp_void_count x ai_has_lead
    (18, 22, -0.09050495847),  // opp_void_count x ai_has_qs_x_opp_voids
    (18, 23, 0.136342346),  // opp_void_count x ai_has_as_x_qs_in_play
    (18, 24, 0.07135773204),  // opp_void_count x ai_has_ks_x_qs_in_play
    (18, 25, 0.0005977918304),  // opp_void_count x ai_top_cards_x_hearts_remaining
    (18, 26, -0.09119666253),  // opp_void_count x ai_has_lead_x_top_card_count
    (18, 27, -0.1859976038),  // opp_void_count x ai_took_all_penalties
    (18, 28, -0.1108934297),  // opp_void_count x opp_took_all_penalties
    (18, 29, 0.07680918658),  // opp_void_count x qs_holder_other_spades
    (18, 30, -0.2747667035),  // opp_void_count x qs_holder_void_count
    (18, 31, -0.03488509342),  // opp_void_count x ai_can_lead_spades
    (18, 32, -0.08009185277),  // opp_void_count x ai_safe_card_count
    (18, 33, 0.05016837717),  // opp_void_count x ai_low_hearts
    (18, 34, 0.04504464132),  // opp_void_count x ai_can_lead_spades_x_qs_exposed
    (19, 20, 0.1830575701),  // ai_longest_suit x ai_shortest_nonvoid_suit
    (19, 21, -0.5268663847),  // ai_longest_suit x ai_has_lead
    (19, 22, 0.02298544738),  // ai_longest_suit x ai_has_qs_x_opp_voids
    (19, 23, 0.4307729859),  // ai_longest_suit x ai_has_as_x_qs_in_play
    (19, 24, 0.2764690291),  // ai_longest_suit x ai_has_ks_x_qs_in_play
    (19, 25, -0.02755652474),  // ai_longest_suit x ai_top_cards_x_hearts_remaining
    (19, 26, 0.1566259332),  // ai_longest_suit x ai_has_lead_x_top_card_count
    (19, 27, -0.1560797293),  // ai_longest_suit x ai_took_all_penalties
    (19, 28, 0.3968287646),  // ai_longest_suit x opp_took_all_penalties
    (19, 29, -0.3717716727),  // ai_longest_suit x qs_holder_other_spades
    (19, 30, 0.4317264137),  // ai_longest_suit x qs_holder_void_count
    (19, 31, 0.006685615663),  // ai_longest_suit x ai_can_lead_spades
    (19, 32, 0.01618832804),  // ai_longest_suit x ai_safe_card_count
    (19, 33, -0.1974302216),  // ai_longest_suit x ai_low_hearts
    (19, 34, 0.5125167012),  // ai_longest_suit x ai_can_lead_spades_x_qs_exposed
    (20, 21, -0.2440097208),  // ai_shortest_nonvoid_suit x ai_has_lead
    (20, 22, 0.1711586734),  // ai_shortest_nonvoid_suit x ai_has_qs_x_opp_voids
    (20, 23, -0.2238187998),  // ai_shortest_nonvoid_suit x ai_has_as_x_qs_in_play
    (20, 24, -0.01284362897),  // ai_shortest_nonvoid_suit x ai_has_ks_x_qs_in_play
    (20, 25, -0.006533295038),  // ai_shortest_nonvoid_suit x ai_top_cards_x_hearts_remaining
    (20, 26, -0.05727213575),  // ai_shortest_nonvoid_suit x ai_has_lead_x_top_card_count
    (20, 27, 0.03515292587),  // ai_shortest_nonvoid_suit x ai_took_all_penalties
    (20, 28, 0.1694695879),  // ai_shortest_nonvoid_suit x opp_took_all_penalties
    (20, 29, 0.00435817309),  // ai_shortest_nonvoid_suit x qs_holder_other_spades
    (20, 30, -0.1018792374),  // ai_shortest_nonvoid_suit x qs_holder_void_count
    (20, 31, 0.2338790326),  // ai_shortest_nonvoid_suit x ai_can_lead_spades
    (20, 32, 0.08124582881),  // ai_shortest_nonvoid_suit x ai_safe_card_count
    (20, 33, -0.06300921188),  // ai_shortest_nonvoid_suit x ai_low_hearts
    (20, 34, -0.2724927762),  // ai_shortest_nonvoid_suit x ai_can_lead_spades_x_qs_exposed
    (21, 22, 0.02108630283),  // ai_has_lead x ai_has_qs_x_opp_voids
    (21, 23, 0.05981544084),  // ai_has_lead x ai_has_as_x_qs_in_play
    (21, 24, 0.06212178208),  // ai_has_lead x ai_has_ks_x_qs_in_play
    (21, 25, 0.01878478112),  // ai_has_lead x ai_top_cards_x_hearts_remaining
    (21, 26, 0.02638733126),  // ai_has_lead x ai_has_lead_x_top_card_count
    (21, 27, 0.2798742689),  // ai_has_lead x ai_took_all_penalties
    (21, 28, 0.2184506852),  // ai_has_lead x opp_took_all_penalties
    (21, 29, 0.02253416499),  // ai_has_lead x qs_holder_other_spades
    (21, 30, 0.02405954821),  // ai_has_lead x qs_holder_void_count
    (21, 31, -0.2935431084),  // ai_has_lead x ai_can_lead_spades
    (21, 32, -0.5384086209),  // ai_has_lead x ai_safe_card_count
    (21, 33, -0.5193897392),  // ai_has_lead x ai_low_hearts
    (21, 34, -0.08485679475),  // ai_has_lead x ai_can_lead_spades_x_qs_exposed
    (22, 23, -0.1683225011),  // ai_has_qs_x_opp_voids x ai_has_as_x_qs_in_play
    (22, 24, -0.3372138793),  // ai_has_qs_x_opp_voids x ai_has_ks_x_qs_in_play
    (22, 25, -0.04366485525),  // ai_has_qs_x_opp_voids x ai_top_cards_x_hearts_remaining
    (22, 26, 0.01251704878),  // ai_has_qs_x_opp_voids x ai_has_lead_x_top_card_count
    (22, 27, 0.3292601443),  // ai_has_qs_x_opp_voids x ai_took_all_penalties
    (22, 28, 0.02236351218),  // ai_has_qs_x_opp_voids x opp_took_all_penalties
    (22, 29, -0.0850639674),  // ai_has_qs_x_opp_voids x qs_holder_other_spades
    (22, 30, -0.1577922658),  // ai_has_qs_x_opp_voids x qs_holder_void_count
    (22, 32, -0.2177996874),  // ai_has_qs_x_opp_voids x ai_safe_card_count
    (22, 33, 0.05335441921),  // ai_has_qs_x_opp_voids x ai_low_hearts
    (23, 24, 0.2613546284),  // ai_has_as_x_qs_in_play x ai_has_ks_x_qs_in_play
    (23, 25, 0.02817511875),  // ai_has_as_x_qs_in_play x ai_top_cards_x_hearts_remaining
    (23, 26, 0.007128023322),  // ai_has_as_x_qs_in_play x ai_has_lead_x_top_card_count
    (23, 27, 0.1077784338),  // ai_has_as_x_qs_in_play x ai_took_all_penalties
    (23, 28, -0.3727381141),  // ai_has_as_x_qs_in_play x opp_took_all_penalties
    (23, 29, -0.1966134311),  // ai_has_as_x_qs_in_play x qs_holder_other_spades
    (23, 30, -0.5354993777),  // ai_has_as_x_qs_in_play x qs_holder_void_count
    (23, 31, 0.2871009825),  // ai_has_as_x_qs_in_play x ai_can_lead_spades
    (23, 32, 0.3924500446),  // ai_has_as_x_qs_in_play x ai_safe_card_count
    (23, 33, 0.1709193972),  // ai_has_as_x_qs_in_play x ai_low_hearts
    (23, 34, 0.1538947459),  // ai_has_as_x_qs_in_play x ai_can_lead_spades_x_qs_exposed
    (24, 25, 0.1048106745),  // ai_has_ks_x_qs_in_play x ai_top_cards_x_hearts_remaining
    (24, 26, -0.3627350235),  // ai_has_ks_x_qs_in_play x ai_has_lead_x_top_card_count
    (24, 27, 0.01793751362),  // ai_has_ks_x_qs_in_play x ai_took_all_penalties
    (24, 28, 0.2136747682),  // ai_has_ks_x_qs_in_play x opp_took_all_penalties
    (24, 29, -0.1623592218),  // ai_has_ks_x_qs_in_play x qs_holder_other_spades
    (24, 30, -0.215765015),  // ai_has_ks_x_qs_in_play x qs_holder_void_count
    (24, 31, -0.08786696176),  // ai_has_ks_x_qs_in_play x ai_can_lead_spades
    (24, 32, 0.2227221004),  // ai_has_ks_x_qs_in_play x ai_safe_card_count
    (24, 33, 0.1975665433),  // ai_has_ks_x_qs_in_play x ai_low_hearts
    (24, 34, 0.2484640956),  // ai_has_ks_x_qs_in_play x ai_can_lead_spades_x_qs_exposed
    (25, 26, -0.01633382903),  // ai_top_cards_x_hearts_remaining x ai_has_lead_x_top_card_count
    (25, 27, 0.04877670079),  // ai_top_cards_x_hearts_remaining x ai_took_all_penalties
    (25, 28, 0.01933850913),  // ai_top_cards_x_hearts_remaining x opp_took_all_penalties
    (25, 29, -0.0198866247),  // ai_top_cards_x_hearts_remaining x qs_holder_other_spades
    (25, 30, 0.07188002319),  // ai_top_cards_x_hearts_remaining x qs_holder_void_count
    (25, 31, -0.02660170923),  // ai_top_cards_x_hearts_remaining x ai_can_lead_spades
    (25, 32, -0.00254527924),  // ai_top_cards_x_hearts_remaining x ai_safe_card_count
    (25, 33, 0.04899526353),  // ai_top_cards_x_hearts_remaining x ai_low_hearts
    (25, 34, 0.04865929292),  // ai_top_cards_x_hearts_remaining x ai_can_lead_spades_x_qs_exposed
    (26, 27, -0.3124972838),  // ai_has_lead_x_top_card_count x ai_took_all_penalties
    (26, 28, -0.03062506576),  // ai_has_lead_x_top_card_count x opp_took_all_penalties
    (26, 29, -0.05488665822),  // ai_has_lead_x_top_card_count x qs_holder_other_spades
    (26, 30, 0.05862500838),  // ai_has_lead_x_top_card_count x qs_holder_void_count
    (26, 31, 0.005887403834),  // ai_has_lead_x_top_card_count x ai_can_lead_spades
    (26, 32, -0.03113718673),  // ai_has_lead_x_top_card_count x ai_safe_card_count
    (26, 33, -0.07136305008),  // ai_has_lead_x_top_card_count x ai_low_hearts
    (26, 34, -0.2687295309),  // ai_has_lead_x_top_card_count x ai_can_lead_spades_x_qs_exposed
    (27, 29, -0.04367820195),  // ai_took_all_penalties x qs_holder_other_spades
    (27, 30, -0.0259534008),  // ai_took_all_penalties x qs_holder_void_count
    (27, 31, 0.3654451015),  // ai_took_all_penalties x ai_can_lead_spades
    (27, 32, -0.02704107246),  // ai_took_all_penalties x ai_safe_card_count
    (27, 33, -0.09392111507),  // ai_took_all_penalties x ai_low_hearts
    (27, 34, 0.3532266442),  // ai_took_all_penalties x ai_can_lead_spades_x_qs_exposed
    (28, 29, 0.5161990575),  // opp_took_all_penalties x qs_holder_other_spades
    (28, 30, -0.6424959813),  // opp_took_all_penalties x qs_holder_void_count
    (28, 31, 0.1785208379),  // opp_took_all_penalties x ai_can_lead_spades
    (28, 32, 0.3707532786),  // opp_took_all_penalties x ai_safe_card_count
    (28, 33, -0.2560406095),  // opp_took_all_penalties x ai_low_hearts
    (29, 30, -0.4254447285),  // qs_holder_other_spades x qs_holder_void_count
    (29, 31, 0.3188270185),  // qs_holder_other_spades x ai_can_lead_spades
    (29, 32, -0.2131537502),  // qs_holder_other_spades x ai_safe_card_count
    (29, 33, -0.09309798133),  // qs_holder_other_spades x ai_low_hearts
    (30, 31, -0.3333764338),  // qs_holder_void_count x ai_can_lead_spades
    (30, 32, 0.1397134491),  // qs_holder_void_count x ai_safe_card_count
    (30, 33, 0.337877652),  // qs_holder_void_count x ai_low_hearts
    (30, 34, -0.842965512),  // qs_holder_void_count x ai_can_lead_spades_x_qs_exposed
    (31, 32, 0.09412519454),  // ai_can_lead_spades x ai_safe_card_count
    (31, 33, 0.2245008779),  // ai_can_lead_spades x ai_low_hearts
    (31, 34, -0.08485679475),  // ai_can_lead_spades x ai_can_lead_spades_x_qs_exposed
    (32, 33, 0.2876936846),  // ai_safe_card_count x ai_low_hearts
    (32, 34, 0.5244983727),  // ai_safe_card_count x ai_can_lead_spades_x_qs_exposed
];

/// Evaluate a position using the combinatorial Ridge regression model.
/// Uses 35 base features + 529 pairwise products. Trained on filtered 20K data.
pub fn eval_position(state: &GameState, ai_player: PlayerIndex) -> f64 {
    let features = extract_features(state, ai_player);
    let mut score = COMBO_BIAS;
    for i in 0..FEATURE_COUNT {
        score += COMBO_BASE_WEIGHTS[i] * features[i];
    }
    for &(i, j, w) in COMBO_PAIR_WEIGHTS.iter() {
        score += w * features[i] * features[j];
    }
    score
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card_set::CardSet;
    use crate::deck::DeckConfig;
    use crate::trick::PlayerIndex;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    #[test]
    fn feature_count_matches() {
        assert_eq!(FEATURE_NAMES.len(), FEATURE_COUNT);
        assert_eq!(EVAL_WEIGHTS.len(), FEATURE_COUNT + 1);
    }

    #[test]
    fn features_on_fresh_full_deal() {
        let mut rng = StdRng::seed_from_u64(42);
        let hands = DeckConfig::Full.deal(&mut rng);
        let state = GameState::new_with_deal(hands, DeckConfig::Full);
        let ai = state.current_player;
        let features = extract_features(&state, ai);

        // At game start: no points taken
        assert_eq!(features[0], 0.0); // ai_points_taken
        assert_eq!(features[1], 0.0); // opp_max_points
        assert_eq!(features[2], 0.0); // opp_total_points

        // All 13 hearts in play
        assert_eq!(features[3], 13.0); // hearts_remaining
        assert_eq!(features[14], 13.0); // hearts_in_play

        // Qs not played yet
        assert_eq!(features[9], 0.0); // qs_already_played

        // AI is leading
        assert_eq!(features[21], 1.0); // ai_has_lead

        // No moon shooting at start (no points taken)
        assert_eq!(features[27], 0.0); // ai_took_all_penalties
        assert_eq!(features[28], 0.0); // opp_took_all_penalties
    }

    #[test]
    fn eval_returns_reasonable_score() {
        let mut rng = StdRng::seed_from_u64(42);
        let hands = DeckConfig::Full.deal(&mut rng);
        let state = GameState::new_with_deal(hands, DeckConfig::Full);
        let ai = state.current_player;

        let score = eval_position(&state, ai);
        // Score should be in a reasonable range for Hearts (0-26 typical)
        assert!(score > -10.0 && score < 40.0, "eval score {} out of range", score);
    }

    #[test]
    fn features_range_on_28_card_positions() {
        // Play forward to 28 cards and verify feature ranges
        for seed in 0..50 {
            let mut rng = StdRng::seed_from_u64(seed);
            let hands = DeckConfig::Full.deal(&mut rng);
            let mut state = GameState::new_with_deal(hands, DeckConfig::Full);

            // Play 6 tricks (24 cards) — always pick first legal move
            let mut cards_played = 0u32;
            while cards_played < 24 {
                let legal = state.legal_moves();
                let card = legal.cards().next().unwrap();
                state.play_card(card);
                cards_played += 1;
            }

            let cards_remaining: u32 = state.hands.iter().map(|h| h.count()).sum();
            assert_eq!(cards_remaining, 28);
            assert!(state.current_trick.is_empty());

            let ai = state.current_player;
            let f = extract_features(&state, ai);

            // Points range
            assert!(f[0] >= 0.0 && f[0] <= 26.0, "ai_points out of range: {}", f[0]);
            assert!(f[1] >= 0.0 && f[1] <= 26.0, "opp_max out of range: {}", f[1]);
            assert!(f[2] >= 0.0 && f[2] <= 26.0, "opp_total out of range: {}", f[2]);

            // Hearts remaining: 0..13
            assert!(f[3] >= 0.0 && f[3] <= 13.0);
            assert_eq!(f[3], f[14]); // hearts_remaining == hearts_in_play

            // Binary features: 0 or 1
            for &idx in &[4, 5, 6, 7, 8, 9, 13, 21, 27, 28, 31] {
                assert!(f[idx] == 0.0 || f[idx] == 1.0, "feature {} = {} not binary", idx, f[idx]);
            }

            // Count features: non-negative
            assert!(f[10] >= 0.0); // ai_spade_count
            assert!(f[11] >= 0.0); // ai_heart_count
            assert!(f[12] >= 0.0); // ai_top_hearts
            assert!(f[15] >= 0.0 && f[15] <= 3.0); // ai_void_count
            assert!(f[16] >= 0.0 && f[16] <= 4.0); // ai_top_card_count
            assert!(f[17] >= 0.0 && f[17] <= 4.0); // ai_top2_card_count
            assert!(f[18] >= 0.0 && f[18] <= 12.0); // opp_void_count (3 opps × 4 suits)
            assert!(f[19] >= 1.0); // ai_longest_suit (must have at least 1 card)

            // New features: non-negative
            assert!(f[29] >= 0.0); // qs_holder_other_spades
            assert!(f[30] >= 0.0 && f[30] <= 3.0); // qs_holder_void_count
            assert!(f[32] >= 0.0); // ai_safe_card_count
            assert!(f[33] >= 0.0); // ai_low_hearts
            assert!(f[34] == 0.0 || f[34] == 1.0); // interaction binary
        }
    }

    #[test]
    fn qs_features_consistent() {
        let mut rng = StdRng::seed_from_u64(42);
        let hands = DeckConfig::Full.deal(&mut rng);
        let state = GameState::new_with_deal(hands, DeckConfig::Full);

        let qs = Card::new(Suit::Spades, Rank::Queen);
        for p in PlayerIndex::all() {
            let f = extract_features(&state, p);
            let holds_qs = state.hands[p.index()].contains(qs);
            assert_eq!(f[4], holds_qs as i32 as f64);

            // If player doesn't have Qs, exposed and protected must be 0
            if !holds_qs {
                assert_eq!(f[5], 0.0); // exposed
                assert_eq!(f[6], 0.0); // protected
            }
            // exposed and protected are mutually exclusive
            assert!(!(f[5] == 1.0 && f[6] == 1.0));
        }
    }

    #[test]
    fn new_features_qs_holder_exposed_with_lead() {
        // Construct a state where:
        // - P1 holds Q♠ with no other spades
        // - P0 (AI) has the lead and holds a spade (not Q♠)
        let hands = [
            // P0 (AI): Ks, 2c, 3c, 4c, 5c, 6c, 7c (has spade, no Qs)
            CardSet::from_cards([
                Card::new(Suit::Spades, Rank::King),
                Card::new(Suit::Clubs, Rank::Two),
                Card::new(Suit::Clubs, Rank::Three),
                Card::new(Suit::Clubs, Rank::Four),
                Card::new(Suit::Clubs, Rank::Five),
                Card::new(Suit::Clubs, Rank::Six),
                Card::new(Suit::Clubs, Rank::Seven),
            ]),
            // P1: Qs alone (no other spades), plus diamonds
            CardSet::from_cards([
                Card::new(Suit::Spades, Rank::Queen),
                Card::new(Suit::Diamonds, Rank::Two),
                Card::new(Suit::Diamonds, Rank::Three),
                Card::new(Suit::Diamonds, Rank::Four),
                Card::new(Suit::Diamonds, Rank::Five),
                Card::new(Suit::Diamonds, Rank::Six),
                Card::new(Suit::Diamonds, Rank::Seven),
            ]),
            // P2: hearts
            CardSet::from_cards([
                Card::new(Suit::Hearts, Rank::Two),
                Card::new(Suit::Hearts, Rank::Three),
                Card::new(Suit::Hearts, Rank::Four),
                Card::new(Suit::Hearts, Rank::Five),
                Card::new(Suit::Hearts, Rank::Six),
                Card::new(Suit::Hearts, Rank::Seven),
                Card::new(Suit::Hearts, Rank::Eight),
            ]),
            // P3: mixed
            CardSet::from_cards([
                Card::new(Suit::Spades, Rank::Ace),
                Card::new(Suit::Diamonds, Rank::Ace),
                Card::new(Suit::Clubs, Rank::Ace),
                Card::new(Suit::Hearts, Rank::Ace),
                Card::new(Suit::Hearts, Rank::King),
                Card::new(Suit::Hearts, Rank::Queen),
                Card::new(Suit::Hearts, Rank::Jack),
            ]),
        ];

        let mut state = GameState::new(hands, DeckConfig::Full, PlayerIndex::P0);
        state.is_first_trick = false; // past first trick

        let f = extract_features(&state, PlayerIndex::P0);

        // Q♠ holder (P1) has 0 other spades
        assert_eq!(f[29], 0.0, "qs_holder_other_spades");

        // Q♠ holder (P1) has: Qs+diamonds = spades+diamonds, void in clubs and hearts
        assert_eq!(f[30], 2.0, "qs_holder_void_count");

        // AI (P0) has lead, has a spade (Ks), doesn't hold Qs
        assert_eq!(f[31], 1.0, "ai_can_lead_spades");

        // Interaction: AI can lead spades AND Q♠ holder has 0 other spades
        assert_eq!(f[34], 1.0, "ai_can_lead_spades_x_qs_exposed");

        // ai_safe_card_count: P0 has 2c..7c in clubs. Opponents' lowest club is Ac (P3).
        // All of P0's clubs (2-7) are below Ac, so 6 safe clubs.
        // P0 has Ks in spades. Opponents have Qs (P1) and As (P3). Qs rank < Ks, so Ks is not safe.
        // Total safe = 6
        assert_eq!(f[32], 6.0, "ai_safe_card_count");

        // ai_low_hearts: P0 has no hearts, so 0
        assert_eq!(f[33], 0.0, "ai_low_hearts");
    }
}
