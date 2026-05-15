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
// Base features = 35, pairwise products = 464, total = 499.
// Train R^2 (no holdout): 0.6416

pub const COMBO_BIAS: f64 = 20.80250337;

pub const COMBO_BASE_WEIGHTS: [f64; 35] = [
    0.4318436896,  // ai_points_taken
    -0.08172956413,  // opp_max_points
    -0.2313050729,  // opp_total_points
    -0.2578550865,  // hearts_remaining
    -0.06948666429,  // ai_has_qs
    0.03452135454,  // ai_has_qs_exposed
    0.1560084489,  // ai_has_qs_protected
    0.02602955637,  // ai_has_as
    0.03169072264,  // ai_has_ks
    -0.004408959211,  // qs_already_played
    -1.278603142,  // ai_spade_count
    0.2839623333,  // ai_heart_count
    0.3435062326,  // ai_top_hearts
    -0.2245630863,  // ai_void_hearts
    -0.2578550865,  // hearts_in_play
    -0.5223371933,  // ai_void_count
    0.06290025371,  // ai_top_card_count
    0.4826604914,  // ai_top2_card_count
    -0.07924261591,  // opp_void_count
    -0.6629324246,  // ai_longest_suit
    -0.3292890139,  // ai_shortest_nonvoid_suit
    0.0,  // ai_has_lead
    0.02161886249,  // ai_has_qs_x_opp_voids
    0.05978305774,  // ai_has_as_x_qs_in_play
    0.06007002572,  // ai_has_ks_x_qs_in_play
    0.03508879644,  // ai_top_cards_x_hearts_remaining
    0.0,  // ai_has_lead_x_top_card_count
    0.2793744333,  // ai_took_all_penalties
    0.2260698132,  // opp_took_all_penalties
    0.02257234334,  // qs_holder_other_spades
    0.02450130988,  // qs_holder_void_count
    -0.342482962,  // ai_can_lead_spades
    -0.769658265,  // ai_safe_card_count
    -0.6588350993,  // ai_low_hearts
    -0.0869810821,  // ai_can_lead_spades_x_qs_exposed
];

pub const COMBO_PAIR_WEIGHTS: &[(usize, usize, f64)] = &[
    (0, 1, 0.01366614948),  // ai_points_taken x opp_max_points
    (0, 2, -0.003939251865),  // ai_points_taken x opp_total_points
    (0, 3, -0.03244261653),  // ai_points_taken x hearts_remaining
    (0, 4, -0.09666941479),  // ai_points_taken x ai_has_qs
    (0, 5, 0.310328401),  // ai_points_taken x ai_has_qs_exposed
    (0, 7, -0.05509342255),  // ai_points_taken x ai_has_as
    (0, 8, -0.02038762891),  // ai_points_taken x ai_has_ks
    (0, 9, 0.100027466),  // ai_points_taken x qs_already_played
    (0, 10, 0.0692739894),  // ai_points_taken x ai_spade_count
    (0, 11, -0.01801575692),  // ai_points_taken x ai_heart_count
    (0, 12, 0.1124236244),  // ai_points_taken x ai_top_hearts
    (0, 13, -0.09814508242),  // ai_points_taken x ai_void_hearts
    (0, 14, -0.03244261652),  // ai_points_taken x hearts_in_play
    (0, 15, 0.04219343873),  // ai_points_taken x ai_void_count
    (0, 16, -0.01848282174),  // ai_points_taken x ai_top_card_count
    (0, 17, 0.0388459049),  // ai_points_taken x ai_top2_card_count
    (0, 18, 0.001499494621),  // ai_points_taken x opp_void_count
    (0, 19, -0.03885561159),  // ai_points_taken x ai_longest_suit
    (0, 20, -0.03706935508),  // ai_points_taken x ai_shortest_nonvoid_suit
    (0, 22, 0.0200253087),  // ai_points_taken x ai_has_qs_x_opp_voids
    (0, 23, 0.4739131663),  // ai_points_taken x ai_has_as_x_qs_in_play
    (0, 24, 0.5015559399),  // ai_points_taken x ai_has_ks_x_qs_in_play
    (0, 25, 0.008351723301),  // ai_points_taken x ai_top_cards_x_hearts_remaining
    (0, 27, 0.08795308763),  // ai_points_taken x ai_took_all_penalties
    (0, 29, 0.1509181952),  // ai_points_taken x qs_holder_other_spades
    (0, 30, 0.01985697044),  // ai_points_taken x qs_holder_void_count
    (0, 31, -0.008830171207),  // ai_points_taken x ai_can_lead_spades
    (0, 32, -0.01463298408),  // ai_points_taken x ai_safe_card_count
    (0, 33, 0.02301767165),  // ai_points_taken x ai_low_hearts
    (0, 34, -0.3797293124),  // ai_points_taken x ai_can_lead_spades_x_qs_exposed
    (1, 2, 0.01262953987),  // opp_max_points x opp_total_points
    (1, 3, -0.03298177832),  // opp_max_points x hearts_remaining
    (1, 4, -0.1193008609),  // opp_max_points x ai_has_qs
    (1, 5, 0.04092296646),  // opp_max_points x ai_has_qs_exposed
    (1, 7, 0.002100658673),  // opp_max_points x ai_has_as
    (1, 8, -0.08023637572),  // opp_max_points x ai_has_ks
    (1, 9, 0.0812152496),  // opp_max_points x qs_already_played
    (1, 10, 0.02866159006),  // opp_max_points x ai_spade_count
    (1, 11, 0.0486406747),  // opp_max_points x ai_heart_count
    (1, 12, 0.02198757179),  // opp_max_points x ai_top_hearts
    (1, 13, -0.01289790823),  // opp_max_points x ai_void_hearts
    (1, 14, -0.03298177833),  // opp_max_points x hearts_in_play
    (1, 15, 0.06190410145),  // opp_max_points x ai_void_count
    (1, 16, 0.08117657152),  // opp_max_points x ai_top_card_count
    (1, 17, 0.0635285806),  // opp_max_points x ai_top2_card_count
    (1, 18, 0.04614840651),  // opp_max_points x opp_void_count
    (1, 19, -0.055630667),  // opp_max_points x ai_longest_suit
    (1, 20, 0.01039825728),  // opp_max_points x ai_shortest_nonvoid_suit
    (1, 22, 0.07392760717),  // opp_max_points x ai_has_qs_x_opp_voids
    (1, 23, 0.1010088753),  // opp_max_points x ai_has_as_x_qs_in_play
    (1, 24, 0.2938745864),  // opp_max_points x ai_has_ks_x_qs_in_play
    (1, 25, -0.01047366774),  // opp_max_points x ai_top_cards_x_hearts_remaining
    (1, 28, 0.02773590431),  // opp_max_points x opp_took_all_penalties
    (1, 29, -0.09607310142),  // opp_max_points x qs_holder_other_spades
    (1, 30, 0.06186096918),  // opp_max_points x qs_holder_void_count
    (1, 31, 0.105391449),  // opp_max_points x ai_can_lead_spades
    (1, 32, -0.08383139787),  // opp_max_points x ai_safe_card_count
    (1, 33, -0.09256972955),  // opp_max_points x ai_low_hearts
    (1, 34, -0.268369823),  // opp_max_points x ai_can_lead_spades_x_qs_exposed
    (2, 3, 0.004930618087),  // opp_total_points x hearts_remaining
    (2, 4, -0.33232013),  // opp_total_points x ai_has_qs
    (2, 5, 0.1091535368),  // opp_total_points x ai_has_qs_exposed
    (2, 7, -0.05309425316),  // opp_total_points x ai_has_as
    (2, 8, 0.04837423287),  // opp_total_points x ai_has_ks
    (2, 9, -0.4712285107),  // opp_total_points x qs_already_played
    (2, 10, 0.04211450974),  // opp_total_points x ai_spade_count
    (2, 11, -0.063100663),  // opp_total_points x ai_heart_count
    (2, 12, 0.09339124815),  // opp_total_points x ai_top_hearts
    (2, 13, -0.009241855403),  // opp_total_points x ai_void_hearts
    (2, 14, 0.004930618079),  // opp_total_points x hearts_in_play
    (2, 15, -0.04648576083),  // opp_total_points x ai_void_count
    (2, 16, -0.1159087186),  // opp_total_points x ai_top_card_count
    (2, 17, -0.02645287317),  // opp_total_points x ai_top2_card_count
    (2, 18, -0.05252430184),  // opp_total_points x opp_void_count
    (2, 19, 0.01413547236),  // opp_total_points x ai_longest_suit
    (2, 20, -0.04855120407),  // opp_total_points x ai_shortest_nonvoid_suit
    (2, 22, 0.1481536153),  // opp_total_points x ai_has_qs_x_opp_voids
    (2, 23, 0.1629049377),  // opp_total_points x ai_has_as_x_qs_in_play
    (2, 24, 0.1660718475),  // opp_total_points x ai_has_ks_x_qs_in_play
    (2, 25, 0.02028680212),  // opp_total_points x ai_top_cards_x_hearts_remaining
    (2, 28, 0.02773590431),  // opp_total_points x opp_took_all_penalties
    (2, 29, 0.07154372346),  // opp_total_points x qs_holder_other_spades
    (2, 30, 0.2608115111),  // opp_total_points x qs_holder_void_count
    (2, 31, -0.08981068546),  // opp_total_points x ai_can_lead_spades
    (2, 32, 0.05877261203),  // opp_total_points x ai_safe_card_count
    (2, 33, 0.1242765424),  // opp_total_points x ai_low_hearts
    (2, 34, -0.5521679282),  // opp_total_points x ai_can_lead_spades_x_qs_exposed
    (3, 4, -0.474337091),  // hearts_remaining x ai_has_qs
    (3, 5, 0.0292956712),  // hearts_remaining x ai_has_qs_exposed
    (3, 7, 0.007776390649),  // hearts_remaining x ai_has_as
    (3, 8, 0.01506185043),  // hearts_remaining x ai_has_ks
    (3, 9, 0.2565681053),  // hearts_remaining x qs_already_played
    (3, 10, -0.005821251626),  // hearts_remaining x ai_spade_count
    (3, 11, 0.006710539287),  // hearts_remaining x ai_heart_count
    (3, 12, 0.01470084654),  // hearts_remaining x ai_top_hearts
    (3, 13, -0.06602039414),  // hearts_remaining x ai_void_hearts
    (3, 14, 0.01078124339),  // hearts_remaining x hearts_in_play
    (3, 15, 0.05563948674),  // hearts_remaining x ai_void_count
    (3, 16, 0.03508879644),  // hearts_remaining x ai_top_card_count
    (3, 17, 0.01257199742),  // hearts_remaining x ai_top2_card_count
    (3, 18, 0.02909236733),  // hearts_remaining x opp_void_count
    (3, 19, -0.01668408226),  // hearts_remaining x ai_longest_suit
    (3, 20, 0.00491520122),  // hearts_remaining x ai_shortest_nonvoid_suit
    (3, 22, 0.1128662884),  // hearts_remaining x ai_has_qs_x_opp_voids
    (3, 23, 0.1403616466),  // hearts_remaining x ai_has_as_x_qs_in_play
    (3, 24, 0.1132825469),  // hearts_remaining x ai_has_ks_x_qs_in_play
    (3, 25, -0.005340716019),  // hearts_remaining x ai_top_cards_x_hearts_remaining
    (3, 27, -0.04222209484),  // hearts_remaining x ai_took_all_penalties
    (3, 28, -0.07087279233),  // hearts_remaining x opp_took_all_penalties
    (3, 29, 0.0709785448),  // hearts_remaining x qs_holder_other_spades
    (3, 30, 0.03784854684),  // hearts_remaining x qs_holder_void_count
    (3, 31, 0.00924600081),  // hearts_remaining x ai_can_lead_spades
    (3, 32, -0.000585923882),  // hearts_remaining x ai_safe_card_count
    (3, 33, -0.09117071629),  // hearts_remaining x ai_low_hearts
    (3, 34, -0.1988568267),  // hearts_remaining x ai_can_lead_spades_x_qs_exposed
    (4, 5, 0.03452135454),  // ai_has_qs x ai_has_qs_exposed
    (4, 7, -0.2308811164),  // ai_has_qs x ai_has_as
    (4, 8, 0.1456408652),  // ai_has_qs x ai_has_ks
    (4, 10, -0.2832328301),  // ai_has_qs x ai_spade_count
    (4, 11, 0.2657261156),  // ai_has_qs x ai_heart_count
    (4, 12, -0.1794580954),  // ai_has_qs x ai_top_hearts
    (4, 14, -0.474337091),  // ai_has_qs x hearts_in_play
    (4, 15, -0.02304717249),  // ai_has_qs x ai_void_count
    (4, 16, 0.03198967714),  // ai_has_qs x ai_top_card_count
    (4, 17, 0.02233577141),  // ai_has_qs x ai_top2_card_count
    (4, 18, 0.02161886249),  // ai_has_qs x opp_void_count
    (4, 19, 0.009572789699),  // ai_has_qs x ai_longest_suit
    (4, 20, -0.2132885793),  // ai_has_qs x ai_shortest_nonvoid_suit
    (4, 22, 0.02161886249),  // ai_has_qs x ai_has_qs_x_opp_voids
    (4, 23, -0.2308811164),  // ai_has_qs x ai_has_as_x_qs_in_play
    (4, 24, 0.1456408652),  // ai_has_qs x ai_has_ks_x_qs_in_play
    (4, 25, 0.1383018414),  // ai_has_qs x ai_top_cards_x_hearts_remaining
    (4, 27, -0.06632327069),  // ai_has_qs x ai_took_all_penalties
    (4, 28, -0.07467497391),  // ai_has_qs x opp_took_all_penalties
    (4, 29, -0.2832328301),  // ai_has_qs x qs_holder_other_spades
    (4, 30, -0.02304717249),  // ai_has_qs x qs_holder_void_count
    (4, 32, 0.3732204667),  // ai_has_qs x ai_safe_card_count
    (4, 33, 0.1114592243),  // ai_has_qs x ai_low_hearts
    (5, 7, -0.2608853723),  // ai_has_qs_exposed x ai_has_as
    (5, 8, -0.1924015368),  // ai_has_qs_exposed x ai_has_ks
    (5, 10, -0.1352637899),  // ai_has_qs_exposed x ai_spade_count
    (5, 11, -0.3697496416),  // ai_has_qs_exposed x ai_heart_count
    (5, 12, 0.5187806799),  // ai_has_qs_exposed x ai_top_hearts
    (5, 14, 0.0292956712),  // ai_has_qs_exposed x hearts_in_play
    (5, 15, 0.01294958827),  // ai_has_qs_exposed x ai_void_count
    (5, 16, 0.04650375793),  // ai_has_qs_exposed x ai_top_card_count
    (5, 17, 0.1496484279),  // ai_has_qs_exposed x ai_top2_card_count
    (5, 18, -0.2575260056),  // ai_has_qs_exposed x opp_void_count
    (5, 19, 0.2615498487),  // ai_has_qs_exposed x ai_longest_suit
    (5, 20, 0.2863221707),  // ai_has_qs_exposed x ai_shortest_nonvoid_suit
    (5, 22, -0.2575260056),  // ai_has_qs_exposed x ai_has_qs_x_opp_voids
    (5, 23, -0.2608853723),  // ai_has_qs_exposed x ai_has_as_x_qs_in_play
    (5, 24, -0.1924015368),  // ai_has_qs_exposed x ai_has_ks_x_qs_in_play
    (5, 25, 0.03648188909),  // ai_has_qs_exposed x ai_top_cards_x_hearts_remaining
    (5, 27, -0.2830461858),  // ai_has_qs_exposed x ai_took_all_penalties
    (5, 28, 0.03751618014),  // ai_has_qs_exposed x opp_took_all_penalties
    (5, 29, -0.1352637899),  // ai_has_qs_exposed x qs_holder_other_spades
    (5, 30, 0.01294958827),  // ai_has_qs_exposed x qs_holder_void_count
    (5, 32, 0.3837404646),  // ai_has_qs_exposed x ai_safe_card_count
    (5, 33, 0.547308325),  // ai_has_qs_exposed x ai_low_hearts
    (7, 8, 0.3149679727),  // ai_has_as x ai_has_ks
    (7, 9, -0.03375350137),  // ai_has_as x qs_already_played
    (7, 10, -0.1442154061),  // ai_has_as x ai_spade_count
    (7, 11, -0.06485457372),  // ai_has_as x ai_heart_count
    (7, 12, 0.05214606257),  // ai_has_as x ai_top_hearts
    (7, 13, -0.1033825404),  // ai_has_as x ai_void_hearts
    (7, 14, 0.007776390649),  // ai_has_as x hearts_in_play
    (7, 15, 0.08747701496),  // ai_has_as x ai_void_count
    (7, 16, 0.1227561851),  // ai_has_as x ai_top_card_count
    (7, 17, 0.1680259333),  // ai_has_as x ai_top2_card_count
    (7, 18, 0.1187036474),  // ai_has_as x opp_void_count
    (7, 19, 0.01243748047),  // ai_has_as x ai_longest_suit
    (7, 20, 0.1598551028),  // ai_has_as x ai_shortest_nonvoid_suit
    (7, 22, -0.1659114162),  // ai_has_as x ai_has_qs_x_opp_voids
    (7, 23, 0.05978305774),  // ai_has_as x ai_has_as_x_qs_in_play
    (7, 24, 0.2610285901),  // ai_has_as x ai_has_ks_x_qs_in_play
    (7, 25, -0.02039113247),  // ai_has_as x ai_top_cards_x_hearts_remaining
    (7, 27, -0.2172070963),  // ai_has_as x ai_took_all_penalties
    (7, 28, -0.120736839),  // ai_has_as x opp_took_all_penalties
    (7, 29, -0.1927649333),  // ai_has_as x qs_holder_other_spades
    (7, 30, -0.5322956337),  // ai_has_as x qs_holder_void_count
    (7, 31, 0.2569106727),  // ai_has_as x ai_can_lead_spades
    (7, 32, -0.04447182515),  // ai_has_as x ai_safe_card_count
    (7, 33, 0.05203012596),  // ai_has_as x ai_low_hearts
    (7, 34, 0.1579609719),  // ai_has_as x ai_can_lead_spades_x_qs_exposed
    (8, 9, -0.02837930308),  // ai_has_ks x qs_already_played
    (8, 10, -0.1083450797),  // ai_has_ks x ai_spade_count
    (8, 11, 0.008269036411),  // ai_has_ks x ai_heart_count
    (8, 12, -0.00501578073),  // ai_has_ks x ai_top_hearts
    (8, 13, 0.3896541316),  // ai_has_ks x ai_void_hearts
    (8, 14, 0.01506185043),  // ai_has_ks x hearts_in_play
    (8, 15, 0.1515456748),  // ai_has_ks x ai_void_count
    (8, 16, -0.3010567205),  // ai_has_ks x ai_top_card_count
    (8, 17, 0.006083568386),  // ai_has_ks x ai_top2_card_count
    (8, 18, 0.06274856157),  // ai_has_ks x opp_void_count
    (8, 19, -0.027181607),  // ai_has_ks x ai_longest_suit
    (8, 20, -0.03140363299),  // ai_has_ks x ai_shortest_nonvoid_suit
    (8, 22, -0.3339225824),  // ai_has_ks x ai_has_qs_x_opp_voids
    (8, 23, 0.2610285901),  // ai_has_ks x ai_has_as_x_qs_in_play
    (8, 24, 0.06007002572),  // ai_has_ks x ai_has_ks_x_qs_in_play
    (8, 25, 0.0335395012),  // ai_has_ks x ai_top_cards_x_hearts_remaining
    (8, 27, -0.2001379961),  // ai_has_ks x ai_took_all_penalties
    (8, 28, -0.1184823402),  // ai_has_ks x opp_took_all_penalties
    (8, 29, -0.1594311941),  // ai_has_ks x qs_holder_other_spades
    (8, 30, -0.2134284178),  // ai_has_ks x qs_holder_void_count
    (8, 31, -0.1139501425),  // ai_has_ks x ai_can_lead_spades
    (8, 32, -0.05470078781),  // ai_has_ks x ai_safe_card_count
    (8, 33, 0.280435866),  // ai_has_ks x ai_low_hearts
    (8, 34, 0.2550054734),  // ai_has_ks x ai_can_lead_spades_x_qs_exposed
    (9, 10, 1.286723699),  // qs_already_played x ai_spade_count
    (9, 11, -0.2896858626),  // qs_already_played x ai_heart_count
    (9, 12, -0.3265434849),  // qs_already_played x ai_top_hearts
    (9, 13, 0.2112240608),  // qs_already_played x ai_void_hearts
    (9, 14, 0.2565681053),  // qs_already_played x hearts_in_play
    (9, 15, 0.5262869752),  // qs_already_played x ai_void_count
    (9, 16, -0.07053892631),  // qs_already_played x ai_top_card_count
    (9, 17, -0.4807401046),  // qs_already_played x ai_top2_card_count
    (9, 18, 0.07755550515),  // qs_already_played x opp_void_count
    (9, 19, 0.6597474845),  // qs_already_played x ai_longest_suit
    (9, 20, 0.3230809095),  // qs_already_played x ai_shortest_nonvoid_suit
    (9, 25, -0.0332966572),  // qs_already_played x ai_top_cards_x_hearts_remaining
    (9, 27, -0.2758566646),  // qs_already_played x ai_took_all_penalties
    (9, 28, -0.2293880354),  // qs_already_played x opp_took_all_penalties
    (9, 31, 0.3356064346),  // qs_already_played x ai_can_lead_spades
    (9, 32, 0.77300855),  // qs_already_played x ai_safe_card_count
    (9, 33, 0.6631522915),  // qs_already_played x ai_low_hearts
    (10, 11, -0.03769512585),  // ai_spade_count x ai_heart_count
    (10, 12, 0.09415439949),  // ai_spade_count x ai_top_hearts
    (10, 13, 0.08611615649),  // ai_spade_count x ai_void_hearts
    (10, 14, -0.005821251631),  // ai_spade_count x hearts_in_play
    (10, 15, -0.07163429084),  // ai_spade_count x ai_void_count
    (10, 16, -0.2835365904),  // ai_spade_count x ai_top_card_count
    (10, 17, -0.2101560665),  // ai_spade_count x ai_top2_card_count
    (10, 18, -0.009417909945),  // ai_spade_count x opp_void_count
    (10, 19, 0.1269874753),  // ai_spade_count x ai_longest_suit
    (10, 20, -0.02349324012),  // ai_spade_count x ai_shortest_nonvoid_suit
    (10, 22, -0.08964930023),  // ai_spade_count x ai_has_qs_x_opp_voids
    (10, 23, -1.20142585),  // ai_spade_count x ai_has_as_x_qs_in_play
    (10, 24, -1.25920866),  // ai_spade_count x ai_has_ks_x_qs_in_play
    (10, 25, 0.03211111599),  // ai_spade_count x ai_top_cards_x_hearts_remaining
    (10, 27, 0.1122549094),  // ai_spade_count x ai_took_all_penalties
    (10, 28, 0.1043298),  // ai_spade_count x opp_took_all_penalties
    (10, 29, 0.4592229802),  // ai_spade_count x qs_holder_other_spades
    (10, 30, 0.1358797504),  // ai_spade_count x qs_holder_void_count
    (10, 31, -0.9953703117),  // ai_spade_count x ai_can_lead_spades
    (10, 32, 0.03361038324),  // ai_spade_count x ai_safe_card_count
    (10, 33, -0.1411182305),  // ai_spade_count x ai_low_hearts
    (10, 34, 0.8038339136),  // ai_spade_count x ai_can_lead_spades_x_qs_exposed
    (11, 12, -0.08524780552),  // ai_heart_count x ai_top_hearts
    (11, 14, 0.006710539283),  // ai_heart_count x hearts_in_play
    (11, 15, -0.2650437385),  // ai_heart_count x ai_void_count
    (11, 16, -0.5514569394),  // ai_heart_count x ai_top_card_count
    (11, 17, -0.1675703394),  // ai_heart_count x ai_top2_card_count
    (11, 18, -0.04849162924),  // ai_heart_count x opp_void_count
    (11, 19, 0.1072717178),  // ai_heart_count x ai_longest_suit
    (11, 20, -0.08274981233),  // ai_heart_count x ai_shortest_nonvoid_suit
    (11, 22, 0.04364955639),  // ai_heart_count x ai_has_qs_x_opp_voids
    (11, 23, 0.1776283844),  // ai_heart_count x ai_has_as_x_qs_in_play
    (11, 24, -0.04987688669),  // ai_heart_count x ai_has_ks_x_qs_in_play
    (11, 25, 0.05276323429),  // ai_heart_count x ai_top_cards_x_hearts_remaining
    (11, 27, 0.2161754401),  // ai_heart_count x ai_took_all_penalties
    (11, 28, -0.1351866974),  // ai_heart_count x opp_took_all_penalties
    (11, 29, 0.1911680306),  // ai_heart_count x qs_holder_other_spades
    (11, 30, -0.3274083323),  // ai_heart_count x qs_holder_void_count
    (11, 31, -0.1806478991),  // ai_heart_count x ai_can_lead_spades
    (11, 32, 0.06171017849),  // ai_heart_count x ai_safe_card_count
    (11, 33, 0.1361775576),  // ai_heart_count x ai_low_hearts
    (11, 34, -0.3660694147),  // ai_heart_count x ai_can_lead_spades_x_qs_exposed
    (12, 14, 0.01470084654),  // ai_top_hearts x hearts_in_play
    (12, 15, 0.1089489561),  // ai_top_hearts x ai_void_count
    (12, 16, -0.1904188036),  // ai_top_hearts x ai_top_card_count
    (12, 17, -0.159200134),  // ai_top_hearts x ai_top2_card_count
    (12, 18, 0.1061549767),  // ai_top_hearts x opp_void_count
    (12, 19, -0.229250078),  // ai_top_hearts x ai_longest_suit
    (12, 20, 0.102748029),  // ai_top_hearts x ai_shortest_nonvoid_suit
    (12, 22, -0.1021214532),  // ai_top_hearts x ai_has_qs_x_opp_voids
    (12, 23, 0.1131333621),  // ai_top_hearts x ai_has_as_x_qs_in_play
    (12, 24, -0.143131335),  // ai_top_hearts x ai_has_ks_x_qs_in_play
    (12, 25, 0.02019116523),  // ai_top_hearts x ai_top_cards_x_hearts_remaining
    (12, 27, -0.2825176795),  // ai_top_hearts x ai_took_all_penalties
    (12, 28, -0.2468385369),  // ai_top_hearts x opp_took_all_penalties
    (12, 29, 0.1702239868),  // ai_top_hearts x qs_holder_other_spades
    (12, 30, -0.01959303995),  // ai_top_hearts x qs_holder_void_count
    (12, 31, 0.0859367723),  // ai_top_hearts x ai_can_lead_spades
    (12, 32, 0.04164303266),  // ai_top_hearts x ai_safe_card_count
    (12, 33, -0.4013821347),  // ai_top_hearts x ai_low_hearts
    (12, 34, 0.2858950355),  // ai_top_hearts x ai_can_lead_spades_x_qs_exposed
    (13, 14, -0.06602039414),  // ai_void_hearts x hearts_in_play
    (13, 15, 0.162947598),  // ai_void_hearts x ai_void_count
    (13, 16, -0.1121031076),  // ai_void_hearts x ai_top_card_count
    (13, 17, -0.1473127858),  // ai_void_hearts x ai_top2_card_count
    (13, 18, -0.09349756542),  // ai_void_hearts x opp_void_count
    (13, 19, 0.132592539),  // ai_void_hearts x ai_longest_suit
    (13, 20, -0.1547961025),  // ai_void_hearts x ai_shortest_nonvoid_suit
    (13, 25, 0.01147994152),  // ai_void_hearts x ai_top_cards_x_hearts_remaining
    (13, 29, 0.4437728314),  // ai_void_hearts x qs_holder_other_spades
    (13, 30, -0.003835167329),  // ai_void_hearts x qs_holder_void_count
    (13, 31, 0.1328600961),  // ai_void_hearts x ai_can_lead_spades
    (13, 32, -0.09030346666),  // ai_void_hearts x ai_safe_card_count
    (14, 15, 0.05563948674),  // hearts_in_play x ai_void_count
    (14, 16, 0.03508879644),  // hearts_in_play x ai_top_card_count
    (14, 17, 0.01257199742),  // hearts_in_play x ai_top2_card_count
    (14, 18, 0.02909236733),  // hearts_in_play x opp_void_count
    (14, 19, -0.01668408225),  // hearts_in_play x ai_longest_suit
    (14, 20, 0.004915201219),  // hearts_in_play x ai_shortest_nonvoid_suit
    (14, 22, 0.1128662884),  // hearts_in_play x ai_has_qs_x_opp_voids
    (14, 23, 0.1403616466),  // hearts_in_play x ai_has_as_x_qs_in_play
    (14, 24, 0.1132825469),  // hearts_in_play x ai_has_ks_x_qs_in_play
    (14, 25, -0.00534071602),  // hearts_in_play x ai_top_cards_x_hearts_remaining
    (14, 27, -0.04222209484),  // hearts_in_play x ai_took_all_penalties
    (14, 28, -0.07087279233),  // hearts_in_play x opp_took_all_penalties
    (14, 29, 0.0709785448),  // hearts_in_play x qs_holder_other_spades
    (14, 30, 0.03784854684),  // hearts_in_play x qs_holder_void_count
    (14, 31, 0.00924600082),  // hearts_in_play x ai_can_lead_spades
    (14, 32, -0.0005859239515),  // hearts_in_play x ai_safe_card_count
    (14, 33, -0.0911707165),  // hearts_in_play x ai_low_hearts
    (14, 34, -0.1988568267),  // hearts_in_play x ai_can_lead_spades_x_qs_exposed
    (15, 16, -0.2211168446),  // ai_void_count x ai_top_card_count
    (15, 17, 0.2115029536),  // ai_void_count x ai_top2_card_count
    (15, 18, -0.006135425494),  // ai_void_count x opp_void_count
    (15, 19, -0.04671819279),  // ai_void_count x ai_longest_suit
    (15, 20, -0.07764720991),  // ai_void_count x ai_shortest_nonvoid_suit
    (15, 22, -0.1544764175),  // ai_void_count x ai_has_qs_x_opp_voids
    (15, 23, -0.009973316526),  // ai_void_count x ai_has_as_x_qs_in_play
    (15, 24, 0.3848170669),  // ai_void_count x ai_has_ks_x_qs_in_play
    (15, 25, 0.00348403298),  // ai_void_count x ai_top_cards_x_hearts_remaining
    (15, 27, -0.3594073658),  // ai_void_count x ai_took_all_penalties
    (15, 28, -0.06619460046),  // ai_void_count x opp_took_all_penalties
    (15, 29, 0.1662211323),  // ai_void_count x qs_holder_other_spades
    (15, 30, -0.2548299503),  // ai_void_count x qs_holder_void_count
    (15, 31, -0.2690077688),  // ai_void_count x ai_can_lead_spades
    (15, 32, -0.2440413644),  // ai_void_count x ai_safe_card_count
    (15, 33, 0.2362172944),  // ai_void_count x ai_low_hearts
    (15, 34, 0.09652849426),  // ai_void_count x ai_can_lead_spades_x_qs_exposed
    (16, 17, -0.1983407766),  // ai_top_card_count x ai_top2_card_count
    (16, 18, -0.1397919402),  // ai_top_card_count x opp_void_count
    (16, 19, 0.2141160433),  // ai_top_card_count x ai_longest_suit
    (16, 20, -0.1202976703),  // ai_top_card_count x ai_shortest_nonvoid_suit
    (16, 22, 0.02488619057),  // ai_top_card_count x ai_has_qs_x_opp_voids
    (16, 23, 0.04318993645),  // ai_top_card_count x ai_has_as_x_qs_in_play
    (16, 24, -0.4693241933),  // ai_top_card_count x ai_has_ks_x_qs_in_play
    (16, 25, -0.008028560046),  // ai_top_card_count x ai_top_cards_x_hearts_remaining
    (16, 27, -0.3836344487),  // ai_top_card_count x ai_took_all_penalties
    (16, 28, -0.0200151877),  // ai_top_card_count x opp_took_all_penalties
    (16, 29, -0.04603521958),  // ai_top_card_count x qs_holder_other_spades
    (16, 30, 0.09462509546),  // ai_top_card_count x qs_holder_void_count
    (16, 31, -0.02694721775),  // ai_top_card_count x ai_can_lead_spades
    (16, 32, -0.07405026596),  // ai_top_card_count x ai_safe_card_count
    (16, 33, -0.1746062692),  // ai_top_card_count x ai_low_hearts
    (16, 34, -0.2893019002),  // ai_top_card_count x ai_can_lead_spades_x_qs_exposed
    (17, 18, 0.03912387335),  // ai_top2_card_count x opp_void_count
    (17, 19, 0.01932966263),  // ai_top2_card_count x ai_longest_suit
    (17, 20, 0.06498678908),  // ai_top2_card_count x ai_shortest_nonvoid_suit
    (17, 22, 0.1236993489),  // ai_top2_card_count x ai_has_qs_x_opp_voids
    (17, 23, -0.4971013634),  // ai_top2_card_count x ai_has_as_x_qs_in_play
    (17, 24, -0.01638872134),  // ai_top2_card_count x ai_has_ks_x_qs_in_play
    (17, 25, 0.02432217659),  // ai_top2_card_count x ai_top_cards_x_hearts_remaining
    (17, 27, 0.154518767),  // ai_top2_card_count x ai_took_all_penalties
    (17, 28, -0.04059479186),  // ai_top2_card_count x opp_took_all_penalties
    (17, 29, 0.01367040295),  // ai_top2_card_count x qs_holder_other_spades
    (17, 30, -0.04294942873),  // ai_top2_card_count x qs_holder_void_count
    (17, 31, 0.3185288947),  // ai_top2_card_count x ai_can_lead_spades
    (17, 32, -0.1088067679),  // ai_top2_card_count x ai_safe_card_count
    (17, 33, -0.1099728529),  // ai_top2_card_count x ai_low_hearts
    (17, 34, 0.2997405488),  // ai_top2_card_count x ai_can_lead_spades_x_qs_exposed
    (18, 19, 0.02071957462),  // opp_void_count x ai_longest_suit
    (18, 20, -0.01428016898),  // opp_void_count x ai_shortest_nonvoid_suit
    (18, 22, -0.08935881349),  // opp_void_count x ai_has_qs_x_opp_voids
    (18, 23, 0.1352171104),  // opp_void_count x ai_has_as_x_qs_in_play
    (18, 24, 0.06892293697),  // opp_void_count x ai_has_ks_x_qs_in_play
    (18, 25, -0.00330474297),  // opp_void_count x ai_top_cards_x_hearts_remaining
    (18, 27, -0.1845690373),  // opp_void_count x ai_took_all_penalties
    (18, 28, -0.1082296701),  // opp_void_count x opp_took_all_penalties
    (18, 29, 0.0765019635),  // opp_void_count x qs_holder_other_spades
    (18, 30, -0.2763827596),  // opp_void_count x qs_holder_void_count
    (18, 31, -0.04135863049),  // opp_void_count x ai_can_lead_spades
    (18, 32, -0.0813594831),  // opp_void_count x ai_safe_card_count
    (18, 33, 0.04664415806),  // opp_void_count x ai_low_hearts
    (18, 34, 0.04579116072),  // opp_void_count x ai_can_lead_spades_x_qs_exposed
    (19, 20, 0.1887587602),  // ai_longest_suit x ai_shortest_nonvoid_suit
    (19, 22, 0.02130120474),  // ai_longest_suit x ai_has_qs_x_opp_voids
    (19, 23, 0.427043624),  // ai_longest_suit x ai_has_as_x_qs_in_play
    (19, 24, 0.2744416913),  // ai_longest_suit x ai_has_ks_x_qs_in_play
    (19, 25, -0.01957998173),  // ai_longest_suit x ai_top_cards_x_hearts_remaining
    (19, 27, -0.1529509778),  // ai_longest_suit x ai_took_all_penalties
    (19, 28, 0.4063283258),  // ai_longest_suit x opp_took_all_penalties
    (19, 29, -0.3773864107),  // ai_longest_suit x qs_holder_other_spades
    (19, 30, 0.4335035053),  // ai_longest_suit x qs_holder_void_count
    (19, 31, -0.005621116992),  // ai_longest_suit x ai_can_lead_spades
    (19, 32, 0.009573594035),  // ai_longest_suit x ai_safe_card_count
    (19, 33, -0.2082508124),  // ai_longest_suit x ai_low_hearts
    (19, 34, 0.4972791111),  // ai_longest_suit x ai_can_lead_spades_x_qs_exposed
    (20, 22, 0.1693460334),  // ai_shortest_nonvoid_suit x ai_has_qs_x_opp_voids
    (20, 23, -0.2226358175),  // ai_shortest_nonvoid_suit x ai_has_as_x_qs_in_play
    (20, 24, -0.01433200185),  // ai_shortest_nonvoid_suit x ai_has_ks_x_qs_in_play
    (20, 25, -0.006620270048),  // ai_shortest_nonvoid_suit x ai_top_cards_x_hearts_remaining
    (20, 27, 0.03627270786),  // ai_shortest_nonvoid_suit x ai_took_all_penalties
    (20, 28, 0.1733272998),  // ai_shortest_nonvoid_suit x opp_took_all_penalties
    (20, 29, 0.00785008442),  // ai_shortest_nonvoid_suit x qs_holder_other_spades
    (20, 30, -0.1009173204),  // ai_shortest_nonvoid_suit x qs_holder_void_count
    (20, 31, 0.2168439471),  // ai_shortest_nonvoid_suit x ai_can_lead_spades
    (20, 32, 0.07817601491),  // ai_shortest_nonvoid_suit x ai_safe_card_count
    (20, 33, -0.06486940791),  // ai_shortest_nonvoid_suit x ai_low_hearts
    (20, 34, -0.2727378228),  // ai_shortest_nonvoid_suit x ai_can_lead_spades_x_qs_exposed
    (22, 23, -0.1659114162),  // ai_has_qs_x_opp_voids x ai_has_as_x_qs_in_play
    (22, 24, -0.3339225824),  // ai_has_qs_x_opp_voids x ai_has_ks_x_qs_in_play
    (22, 25, -0.04358588663),  // ai_has_qs_x_opp_voids x ai_top_cards_x_hearts_remaining
    (22, 27, 0.3289345107),  // ai_has_qs_x_opp_voids x ai_took_all_penalties
    (22, 28, 0.02521747754),  // ai_has_qs_x_opp_voids x opp_took_all_penalties
    (22, 29, -0.08964930023),  // ai_has_qs_x_opp_voids x qs_holder_other_spades
    (22, 30, -0.1544764175),  // ai_has_qs_x_opp_voids x qs_holder_void_count
    (22, 32, -0.2157954876),  // ai_has_qs_x_opp_voids x ai_safe_card_count
    (22, 33, 0.05287779219),  // ai_has_qs_x_opp_voids x ai_low_hearts
    (23, 24, 0.2610285901),  // ai_has_as_x_qs_in_play x ai_has_ks_x_qs_in_play
    (23, 25, 0.0261346612),  // ai_has_as_x_qs_in_play x ai_top_cards_x_hearts_remaining
    (23, 27, 0.1037898148),  // ai_has_as_x_qs_in_play x ai_took_all_penalties
    (23, 28, -0.3735039802),  // ai_has_as_x_qs_in_play x opp_took_all_penalties
    (23, 29, -0.1927649333),  // ai_has_as_x_qs_in_play x qs_holder_other_spades
    (23, 30, -0.5322956337),  // ai_has_as_x_qs_in_play x qs_holder_void_count
    (23, 31, 0.2906641741),  // ai_has_as_x_qs_in_play x ai_can_lead_spades
    (23, 32, 0.3913745047),  // ai_has_as_x_qs_in_play x ai_safe_card_count
    (23, 33, 0.1660629405),  // ai_has_as_x_qs_in_play x ai_low_hearts
    (23, 34, 0.1579609719),  // ai_has_as_x_qs_in_play x ai_can_lead_spades_x_qs_exposed
    (24, 25, 0.08166089565),  // ai_has_ks_x_qs_in_play x ai_top_cards_x_hearts_remaining
    (24, 27, 0.01731846444),  // ai_has_ks_x_qs_in_play x ai_took_all_penalties
    (24, 28, 0.2165292767),  // ai_has_ks_x_qs_in_play x opp_took_all_penalties
    (24, 29, -0.1594311941),  // ai_has_ks_x_qs_in_play x qs_holder_other_spades
    (24, 30, -0.2134284178),  // ai_has_ks_x_qs_in_play x qs_holder_void_count
    (24, 31, -0.08557083948),  // ai_has_ks_x_qs_in_play x ai_can_lead_spades
    (24, 32, 0.2217508219),  // ai_has_ks_x_qs_in_play x ai_safe_card_count
    (24, 33, 0.1890382829),  // ai_has_ks_x_qs_in_play x ai_low_hearts
    (24, 34, 0.2550054734),  // ai_has_ks_x_qs_in_play x ai_can_lead_spades_x_qs_exposed
    (25, 27, 0.02888929964),  // ai_top_cards_x_hearts_remaining x ai_took_all_penalties
    (25, 28, 0.01622155274),  // ai_top_cards_x_hearts_remaining x opp_took_all_penalties
    (25, 29, -0.02610051017),  // ai_top_cards_x_hearts_remaining x qs_holder_other_spades
    (25, 30, 0.07279640065),  // ai_top_cards_x_hearts_remaining x qs_holder_void_count
    (25, 31, -0.02398208033),  // ai_top_cards_x_hearts_remaining x ai_can_lead_spades
    (25, 32, -0.001694843131),  // ai_top_cards_x_hearts_remaining x ai_safe_card_count
    (25, 33, 0.05191545801),  // ai_top_cards_x_hearts_remaining x ai_low_hearts
    (25, 34, 0.02576209332),  // ai_top_cards_x_hearts_remaining x ai_can_lead_spades_x_qs_exposed
    (27, 29, -0.04530545422),  // ai_took_all_penalties x qs_holder_other_spades
    (27, 30, -0.02731143353),  // ai_took_all_penalties x qs_holder_void_count
    (27, 31, 0.368206007),  // ai_took_all_penalties x ai_can_lead_spades
    (27, 32, -0.02441444433),  // ai_took_all_penalties x ai_safe_card_count
    (27, 33, -0.08501979741),  // ai_took_all_penalties x ai_low_hearts
    (27, 34, 0.3456272868),  // ai_took_all_penalties x ai_can_lead_spades_x_qs_exposed
    (28, 29, 0.5171023616),  // opp_took_all_penalties x qs_holder_other_spades
    (28, 30, -0.6407533092),  // opp_took_all_penalties x qs_holder_void_count
    (28, 31, 0.186561466),  // opp_took_all_penalties x ai_can_lead_spades
    (28, 32, 0.3732509928),  // opp_took_all_penalties x ai_safe_card_count
    (28, 33, -0.2504064201),  // opp_took_all_penalties x ai_low_hearts
    (29, 30, -0.4170274693),  // qs_holder_other_spades x qs_holder_void_count
    (29, 31, 0.3253216981),  // qs_holder_other_spades x ai_can_lead_spades
    (29, 32, -0.2162447696),  // qs_holder_other_spades x ai_safe_card_count
    (29, 33, -0.1007928081),  // qs_holder_other_spades x ai_low_hearts
    (30, 31, -0.3323922111),  // qs_holder_void_count x ai_can_lead_spades
    (30, 32, 0.1379334224),  // qs_holder_void_count x ai_safe_card_count
    (30, 33, 0.3289756124),  // qs_holder_void_count x ai_low_hearts
    (30, 34, -0.8341740779),  // qs_holder_void_count x ai_can_lead_spades_x_qs_exposed
    (31, 32, 0.08736829788),  // ai_can_lead_spades x ai_safe_card_count
    (31, 33, 0.2198732462),  // ai_can_lead_spades x ai_low_hearts
    (31, 34, -0.0869810821),  // ai_can_lead_spades x ai_can_lead_spades_x_qs_exposed
    (32, 33, 0.2821193038),  // ai_safe_card_count x ai_low_hearts
    (32, 34, 0.5108640397),  // ai_safe_card_count x ai_can_lead_spades_x_qs_exposed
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
