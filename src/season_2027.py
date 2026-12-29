"""IPL 2027 squad loader, optimal available Playing XI selector (max 4 OS), and Monte Carlo season simulator."""
import numpy as np
import pandas as pd
from sqlalchemy import text
from src.player_ratings import summarize_xi


def load_2027_data(engine) -> tuple[pd.DataFrame, pd.DataFrame]:
    squads = pd.read_sql(text("""
        SELECT team_name, player_name, db_player_name, role, is_overseas,
               acquisition_type, price_cr, is_captain, is_available, note
        FROM dim_squad_2027
        ORDER BY team_name, is_captain DESC, COALESCE(price_cr, 0) DESC, player_name
    """), engine)
    staff = pd.read_sql(text("""
        SELECT team_name, captain, vc_note, head_coach, batting_coach,
               bowling_coach, fielding_coach, mentor, purse_remaining_cr,
               squad_size, overseas_count
        FROM dim_franchise_staff_2027
        ORDER BY team_name
    """), engine)
    return squads, staff


def pick_best_available_xi(
    squad_df: pd.DataFrame,
    team_name: str,
    bat_ratings: dict,
    bowl_ratings: dict,
    max_overseas: int = 4,
) -> list[dict]:
    """Select strongest balanced 11 available players (max 4 OS) scored strictly by role."""
    sub = squad_df[(squad_df["team_name"] == team_name) & (squad_df["is_available"])].copy()
    if len(sub) == 0:
        return []

    def _role_score(row) -> float:
        key = row["db_player_name"] or row["player_name"]
        has_bat = key in bat_ratings
        has_bowl = key in bowl_ratings
        b = bat_ratings.get(key, -0.5) if has_bat else -1.0
        bw = bowl_ratings.get(key, -0.5) if has_bowl else -1.0
        # Market valuation signal helps break ties for marquee/new signings without full IPL history
        price_tb = (float(row["price_cr"]) * 0.15) if pd.notna(row["price_cr"]) else 0.6
        role = str(row["role"])
        if role in ("Batter", "WK-Batter"):
            return b + price_tb
        if role == "Bowler":
            return bw + price_tb
        # All-Rounder: reward combined strength across both skills
        return (0.6 * max(b, -1.5) + 0.6 * max(bw, -1.5)) + 0.35 + price_tb

    sub["score"] = sub.apply(_role_score, axis=1)
    sub = sub.sort_values("score", ascending=False)

    chosen = []
    chosen_names = set()
    os_used = 0

    def _try_add(r) -> bool:
        nonlocal os_used
        if r["player_name"] in chosen_names or len(chosen) >= 11:
            return False
        if r["is_overseas"] and os_used >= max_overseas:
            return False
        chosen.append(r.to_dict())
        chosen_names.add(r["player_name"])
        if r["is_overseas"]:
            os_used += 1
        return True

    # 1. Guarantee captain
    for _, r in sub[sub["is_captain"]].iterrows():
        _try_add(r)

    # 2. Guarantee at least 1 WK-Batter
    for _, r in sub[sub["role"] == "WK-Batter"].iterrows():
        if _try_add(r):
            break

    # 3. Guarantee core balance: top 4 specialist Batters/WK, top 4 specialist Bowlers
    bat_added = sum(1 for p in chosen if p["role"] in ("Batter", "WK-Batter"))
    for _, r in sub[sub["role"].isin(["Batter", "WK-Batter"])].iterrows():
        if bat_added >= 4:
            break
        if _try_add(r):
            bat_added += 1

    bowl_added = sum(1 for p in chosen if p["role"] == "Bowler")
    for _, r in sub[sub["role"] == "Bowler"].iterrows():
        if bowl_added >= 4:
            break
        if _try_add(r):
            bowl_added += 1

    # 4. Fill remaining slots by highest role-specific score
    for _, r in sub.iterrows():
        if len(chosen) >= 11:
            break
        _try_add(r)

    return chosen


def get_2027_team_strength_table(
    squad_df: pd.DataFrame,
    staff_df: pd.DataFrame,
    bat_ratings: dict,
    bowl_ratings: dict,
    team_elo: dict,
    matches_desc: pd.DataFrame,
) -> pd.DataFrame:
    """Compute projected IPL 2027 strength metrics for all 10 franchises using best available XIs."""
    rows = []
    for _, st in staff_df.iterrows():
        team = st["team_name"]
        xi = pick_best_available_xi(squad_df, team, bat_ratings, bowl_ratings)
        xi_keys = [p["db_player_name"] or p["player_name"] for p in xi]
        xsum = summarize_xi(xi_keys, bat_ratings, bowl_ratings)
        t_hist = matches_desc[(matches_desc["team1"] == team) | (matches_desc["team2"] == team)]
        l5 = float((t_hist.head(5)["winner"] == team).mean()) if len(t_hist) > 0 else 0.5
        l10 = float((t_hist.head(10)["winner"] == team).mean()) if len(t_hist) > 0 else 0.5
        rows.append({
            "team_name": team,
            "captain": st["captain"],
            "head_coach": st["head_coach"],
            "elo": round(float(team_elo.get(team, 1500.0)), 1),
            "l5": round(l5, 3),
            "l10": round(l10, 3),
            "xi_bat": xsum["xi_bat"],
            "xi_bowl": xsum["xi_bowl"],
            "xi_net": xsum["xi_net"],
            "os_in_xi": sum(1 for p in xi if p["is_overseas"]),
        })
    return pd.DataFrame(rows)


def get_2027_squad_depth_matrix(
    squad_df: pd.DataFrame,
    staff_df: pd.DataFrame,
    bat_ratings: dict,
    bowl_ratings: dict,
) -> pd.DataFrame:
    """Compute franchise bench strength, role balance, overseas mix & retention/auction depth for IPL 2027."""
    rows = []
    purse_map = staff_df.set_index("team_name")["purse_remaining_cr"].to_dict() if len(staff_df) > 0 else {}
    for team in sorted(squad_df["team_name"].unique().tolist()):
        t_sq = squad_df[squad_df["team_name"] == team].copy()
        avail = t_sq[t_sq["is_available"]].copy()
        best_xi = pick_best_available_xi(squad_df, team, bat_ratings, bowl_ratings)
        xi_names = {p["player_name"] for p in best_xi}
        xi_keys = [p["db_player_name"] or p["player_name"] for p in best_xi]
        xsum = summarize_xi(xi_keys, bat_ratings, bowl_ratings)

        bench = avail[~avail["player_name"].isin(xi_names)].copy()
        bench_scores = []
        for _, r in bench.iterrows():
            key = r["db_player_name"] or r["player_name"]
            role = str(r["role"])
            if role in ("Batter", "WK-Batter") and key in bat_ratings:
                bench_scores.append(float(bat_ratings[key]))
            elif role == "Bowler" and key in bowl_ratings:
                bench_scores.append(float(bowl_ratings[key]))
            elif role == "All-Rounder" and (key in bat_ratings or key in bowl_ratings):
                b = float(bat_ratings.get(key, 0.0))
                bw = float(bowl_ratings.get(key, 0.0))
                bench_scores.append(0.5 * (b + bw))
        bench_rating = round(float(np.mean(bench_scores)), 3) if bench_scores else 0.0

        acq_lower = t_sq["acquisition_type"].fillna("").str.lower()
        retained_cnt = int(acq_lower.str.contains("retain").sum())
        auction_cnt = int(len(t_sq) - retained_cnt)

        rows.append({
            "Team": team,
            "Squad": int(len(t_sq)),
            "OS": int(t_sq["is_overseas"].sum()),
            "Bat": int((t_sq["role"] == "Batter").sum()),
            "WK": int((t_sq["role"] == "WK-Batter").sum()),
            "AR": int((t_sq["role"] == "All-Rounder").sum()),
            "Bowl": int((t_sq["role"] == "Bowler").sum()),
            "Mapped DB": int(t_sq["db_player_name"].notna().sum()),
            "Retained": retained_cnt,
            "Auction/Trade": auction_cnt,
            "XI Net": round(float(xsum["xi_net"]), 3),
            "Bench Rating": bench_rating,
            "Purse Left (Cr)": round(float(purse_map[team]), 2) if team in purse_map and pd.notna(purse_map[team]) else None,
        })
    return pd.DataFrame(rows).sort_values(["XI Net", "Bench Rating"], ascending=False).reset_index(drop=True)


def simulate_ipl_2027_season(
    strength_df: pd.DataFrame,
    prematch_model,
    matches_desc: pd.DataFrame,
    n_sims: int = 1000,
    seed: int = 2027,
) -> pd.DataFrame:
    """Monte Carlo simulation of IPL 2027 (10 teams, 14-match league + Top 4 IPL playoffs)."""
    teams = strength_df["team_name"].tolist()
    n = len(teams)
    idx_map = {t: i for i, t in enumerate(teams)}
    s_map = strength_df.set_index("team_name").to_dict("index")

    # Precompute symmetric neutral-venue win probabilities (avg over toss/chasing = 50/50)
    pair_rows = []
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            t1, t2 = teams[i], teams[j]
            s1, s2 = s_map[t1], s_map[t2]
            h2h = matches_desc[
                ((matches_desc["team1"] == t1) & (matches_desc["team2"] == t2)) |
                ((matches_desc["team1"] == t2) & (matches_desc["team2"] == t1))
            ]
            h2h_t1 = float((h2h["winner"] == t1).mean()) if len(h2h) > 0 else 0.5
            # Average over all 4 (toss_winner, chases) states to remove toss bias in season projection
            for toss_t1 in (1.0, -1.0):
                for t1_ch in (1.0, 0.0):
                    pair_rows.append({
                        "elo_diff": s1["elo"] - s2["elo"],
                        "form_diff_5": s1["l5"] - s2["l5"],
                        "form_diff_10": s1["l10"] - s2["l10"],
                        "h2h_diff": h2h_t1 - 0.5,
                        "xi_bat_diff": s1["xi_bat"] - s2["xi_bat"],
                        "xi_bowl_diff": s1["xi_bowl"] - s2["xi_bowl"],
                        "t1_venue_chase_edge": 0.0,
                        "toss_won_by_t1": toss_t1,
                        "t1_chases": t1_ch,
                    })
            pairs.append((i, j))

    probs_all = prematch_model.predict_proba(pd.DataFrame(pair_rows))[:, 1].reshape(len(pairs), 4).mean(axis=1)
    win_mat = np.full((n, n), 0.5)
    for (i, j), p in zip(pairs, probs_all):
        win_mat[i, j] = p
        win_mat[j, i] = 1.0 - p

    # Build balanced 14-match schedule per team (70 league matches total: each plays 9 once + 5 twice)
    # 5 double-round pairings per team using deterministic circulant offsets
    double_pairs = set()
    for i in range(n):
        for offset in (1, 2):
            j = (i + offset) % n
            double_pairs.add((min(i, j), max(i, j)))
    # Add the 5 opposite pairs (i, i+5) to reach exactly 14 matches/team
    for i in range(5):
        double_pairs.add((i, i + 5))

    schedule = []
    for i in range(n):
        for j in range(i + 1, n):
            schedule.append((i, j))
            if (i, j) in double_pairs:
                schedule.append((j, i))

    rng = np.random.default_rng(seed)
    tot_wins = np.zeros(n)
    playoff_hits = np.zeros(n)
    final_hits = np.zeros(n)
    title_hits = np.zeros(n)

    for _ in range(n_sims):
        wins = np.zeros(n)
        for a, b in schedule:
            if rng.random() < win_mat[a, b]:
                wins[a] += 1
            else:
                wins[b] += 1
        tot_wins += wins
        # Rank with tiny random tiebreaker (simulating NRR)
        order = np.argsort(-(wins + rng.uniform(0, 1e-3, size=n)))
        top4 = order[:4]
        playoff_hits[top4] += 1

        # IPL Playoff format: Q1 (1v2), Eliminator (3v4), Q2 (loser Q1 vs winner Elim), Final
        q1_w, q1_l = (top4[0], top4[1]) if rng.random() < win_mat[top4[0], top4[1]] else (top4[1], top4[0])
        el_w = top4[2] if rng.random() < win_mat[top4[2], top4[3]] else top4[3]
        q2_w = q1_l if rng.random() < win_mat[q1_l, el_w] else el_w
        final_hits[q1_w] += 1
        final_hits[q2_w] += 1
        champ = q1_w if rng.random() < win_mat[q1_w, q2_w] else q2_w
        title_hits[champ] += 1

    out = strength_df[["team_name", "captain", "head_coach", "elo", "xi_bat", "xi_bowl", "xi_net"]].copy()
    out["Proj Wins (14)"] = (tot_wins / n_sims).round(2)
    out["Playoff %"] = (playoff_hits * 100.0 / n_sims).round(1)
    out["Final %"] = (final_hits * 100.0 / n_sims).round(1)
    out["Title %"] = (title_hits * 100.0 / n_sims).round(1)
    return out.sort_values(["Title %", "Proj Wins (14)"], ascending=False).reset_index(drop=True)
