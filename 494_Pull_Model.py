#!/usr/bin/env python
# coding: utf-8

# In[40]:


from pybaseball import playerid_lookup, statcast_pitcher
import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# ------------------------- Model -------------------------
class RunExpectancyNextH:
    def __init__(self, H=3):
        self.H = H
        self.model = None
        self.num_features = [
            'tto_index','pitch_count','rest_days','season_spin_avg_diff',
            'game_spin_drop_15_vs_30','game_spin_trend_last30',
            'recent_outings_rpbf_3','recent_outings_rpbf_7',
            'recent_hardhit_rate_50','recent_bb_rate_50',
            'starter_bf_so_far','score_diff','leverage_index_proxy',
            'upcoming_same_hand_rate_H','upcoming_top3_rate_H'
        ]
        self.cat_features = ['park_id','starter_hand','opponent_team_id']
        self.pipeline = None

    def _season_spin_avgs(self, pitches_hist):
        g = pitches_hist.dropna(subset=['spin_rate']).groupby(['pitcher_id','pitch_type'])['spin_rate'].mean()
        return g.rename('season_spin_avg').reset_index()

    def _attach_spin_baselines(self, pitches_hist, cur_game_pitches):
        season = self._season_spin_avgs(pitches_hist)
        cur = cur_game_pitches.merge(season, on=['pitcher_id','pitch_type'], how='left')
        cur['season_spin_avg_diff'] = cur['spin_rate'] - cur['season_spin_avg']
        return cur

    def _game_spin_windows(self, cur_game_pitches):
        cur = cur_game_pitches.sort_values(['pitcher_id','pitch_number'])
        cur['spin_ma15'] = cur.groupby('pitcher_id')['spin_rate'].transform(lambda s: s.rolling(15, min_periods=1).mean())
        cur['spin_ma30'] = cur.groupby('pitcher_id')['spin_rate'].transform(lambda s: s.rolling(30, min_periods=1).mean())
        cur['spin_first30'] = cur.groupby('pitcher_id')['spin_rate'].transform(lambda s: s.rolling(30, min_periods=30).mean()).groupby(cur['pitcher_id']).transform('first')
        cur['game_spin_drop_15_vs_30'] = (cur['spin_ma15'] - cur['spin_first30'].fillna(cur['spin_ma30'])).fillna(0)
        cur['game_spin_trend_last30'] = cur.groupby('pitcher_id')['spin_rate'].transform(
            lambda s: s.rolling(30, min_periods=5).apply(lambda x: np.polyfit(np.arange(len(x)), x, 1)[0], raw=False)
        ).fillna(0)
        return cur

    def _recent_outings(self, pa_hist, games):
        gk = ['pitcher_id','game_id']
        pa = pa_hist.merge(games[['game_id','game_date']].drop_duplicates(), on='game_id', how='left')
        agg = pa.groupby(gk).agg(runs=('runs_scored','sum'), bf=('pa_id','count'), game_date=('game_date','first')).reset_index()
        agg = agg.sort_values(['pitcher_id','game_date'])
        agg['rpbf'] = agg['runs'] / agg['bf'].replace(0, np.nan)
        agg['recent_outings_rpbf_3'] = agg.groupby('pitcher_id')['rpbf'].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
        agg['recent_outings_rpbf_7'] = agg.groupby('pitcher_id')['rpbf'].transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())
        agg['prev_game_date'] = agg.groupby('pitcher_id')['game_date'].shift(1)
        agg['rest_days'] = (agg['game_date'] - agg['prev_game_date']).dt.days.fillna(10)
        return agg[gk + ['recent_outings_rpbf_3','recent_outings_rpbf_7','rest_days']]

    def _recent_rates_in_game(self, cur_game_pitches):
        cur = cur_game_pitches.sort_values(['pitcher_id','pitch_number'])
        hh = (cur['launch_speed'] >= 95).astype('float') if 'launch_speed' in cur.columns else pd.Series(0.0, index=cur.index)
        bb = (cur['is_walk'].fillna(0).astype(int)) if 'is_walk' in cur.columns else pd.Series(0, index=cur.index)
        cur['recent_hardhit_rate_50'] = hh.groupby(cur['pitcher_id']).transform(lambda s: s.rolling(50, min_periods=10).mean()).fillna(0)
        cur['recent_bb_rate_50'] = bb.groupby(cur['pitcher_id']).transform(lambda s: s.rolling(50, min_periods=10).mean()).fillna(0)
        return cur

    def _compute_tto_and_counts(self, pa_cur_game):
        pa_cur_game = pa_cur_game.sort_values(['pitcher_id','pa_seq_for_pitcher'])
        pa_cur_game['unique_batters_seen'] = pa_cur_game.groupby('pitcher_id')['batter_id'].transform(lambda s: s.expanding().apply(lambda x: len(pd.unique(x)), raw=False))
        pa_cur_game['tto_index'] = np.floor((pa_cur_game['unique_batters_seen'] - 1) / 9).clip(lower=0)
        pa_cur_game['starter_bf_so_far'] = pa_cur_game.groupby('pitcher_id').cumcount() + 1
        pa_cur_game['pitch_count'] = pa_cur_game.groupby('pitcher_id')['pitches_in_pa'].cumsum()
        return pa_cur_game

    def _label_next_H_runs(self, pa_cur_game):
        pa_cur_game = pa_cur_game.sort_values(['pitcher_id','pa_seq_for_pitcher'])
        runs = pa_cur_game['runs_scored'].fillna(0).to_numpy()
        idx = pa_cur_game[['pitcher_id','pa_seq_for_pitcher']].to_numpy()
        next_sum = np.zeros(len(pa_cur_game))
        pos_by_pid = {}
        for i,(pid,seq) in enumerate(idx):
            pos_by_pid.setdefault(pid, []).append(i)
        for pid, positions in pos_by_pid.items():
            arr = np.array(positions)
            for j, i_abs in enumerate(arr):
                take = arr[j+1:j+1+self.H]
                next_sum[i_abs] = runs[take].sum() if len(take)>0 else 0.0
        pa_cur_game['target_runs_next_H'] = next_sum
        return pa_cur_game

    def _lineup_window_features(self, pa_cur_game):
        pa_cur_game = pa_cur_game.sort_values(['pitcher_id','pa_seq_for_pitcher'])
        hand = pa_cur_game['batter_hand'].map({'R':1,'L':0}).fillna(0.5)
        top3 = pa_cur_game['batting_order_spot'].apply(lambda x: 1 if x in [1,2,3] else 0).fillna(0)
        grp = pa_cur_game.groupby('pitcher_id')
        same_hand = []
        top3w = []
        for pid, g in grp:
            h = hand.loc[g.index].to_numpy()
            t = top3.loc[g.index].to_numpy()
            out_sh = np.zeros(len(g))
            out_t3 = np.zeros(len(g))
            for i in range(len(g)):
                window_idx = np.arange(i+1, i+1+self.H)
                window_idx = window_idx[window_idx < len(g)]
                out_sh[i] = h[window_idx].mean() if len(window_idx)>0 else 0.5
                out_t3[i] = t[window_idx].mean() if len(window_idx)>0 else 0.0
            same_hand.append(pd.Series(out_sh, index=g.index))
            top3w.append(pd.Series(out_t3, index=g.index))
        pa_cur_game['upcoming_same_hand_rate_H'] = pd.concat(same_hand).sort_index()
        pa_cur_game['upcoming_top3_rate_H'] = pd.concat(top3w).sort_index()
        return pa_cur_game

    def _make_design_matrix_for_game(self, pitches_hist, pa_hist, games, pitches_cur_game, pa_cur_game):
        cur_p = self._attach_spin_baselines(pitches_hist, pitches_cur_game)
        cur_p = self._game_spin_windows(cur_p)
        cur_p = self._recent_rates_in_game(cur_p)
        pa_cur_game = self._compute_tto_and_counts(pa_cur_game)
        pa_cur_game = self._lineup_window_features(pa_cur_game)
        ro = self._recent_outings(pa_hist, games)
        pa_cur_game = pa_cur_game.merge(ro, on=['pitcher_id','game_id'], how='left')
        last_pitch_in_pa = cur_p.sort_values(['pitcher_id','pa_id','pitch_number']).groupby(['pitcher_id','pa_id']).tail(1)
        x = pa_cur_game.merge(
            last_pitch_in_pa[['pitcher_id','pa_id','season_spin_avg_diff','game_spin_drop_15_vs_30','game_spin_trend_last30','recent_hardhit_rate_50','recent_bb_rate_50']],
            on=['pitcher_id','pa_id'], how='left'
        )
        fill_cols = ['rest_days','season_spin_avg_diff','game_spin_drop_15_vs_30','game_spin_trend_last30','recent_hardhit_rate_50','recent_bb_rate_50']
        x[fill_cols] = x[fill_cols].fillna(0)
        return x

    def fit(self, pitches_hist, pa_hist, games, H=None):
        if H is not None:
            self.H = H
        pa_hist = pa_hist.copy().sort_values(['game_id','pitcher_id','pa_seq_for_pitcher'])
        pa_hist_labeled = self._label_next_H_runs(pa_hist)

        design_blocks = []
        for (gid, pid), pa_g in pa_hist_labeled.groupby(['game_id','pitcher_id']):
            cur_game_pitches = pitches_hist[(pitches_hist['game_id']==gid)&(pitches_hist['pitcher_id']==pid)].copy()
            Xg = self._make_design_matrix_for_game(
                pitches_hist[pitches_hist['pitcher_id']==pid],
                pa_hist[pa_hist['pitcher_id']==pid],
                games,
                cur_game_pitches,
                pa_g.copy()
            )
            design_blocks.append(Xg)

        X = pd.concat(design_blocks, ignore_index=True).dropna(subset=['target_runs_next_H'])
        y = X['target_runs_next_H'].astype(float).values

        feats = self.num_features + self.cat_features
        X = X[feats].copy()
        X[self.cat_features] = X[self.cat_features].astype("string").fillna("UNK")
        X[self.num_features] = X[self.num_features].astype(float)

        try:
            ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        except TypeError:
            ohe = OneHotEncoder(handle_unknown='ignore', sparse=False)

        pre = ColumnTransformer([
            ('cat', ohe, self.cat_features),
            ('num', 'passthrough', self.num_features)
        ], remainder='drop')

        self.pipeline = Pipeline([
            ('prep', pre),
            ('hgb', HistGradientBoostingRegressor(loss='squared_error', max_depth=None, max_bins=255))
        ])
        self.pipeline.fit(X, y)
        self.model = self.pipeline
        return self

    def predict_next_H_runs(self, pitcher_id, game_id, pitches_hist, pa_hist, games, pitches_cur_game, pa_cur_game):
        pa_cur_game = pa_cur_game.copy()
        pa_cur_game = pa_cur_game[(pa_cur_game['pitcher_id']==pitcher_id)&(pa_cur_game['game_id']==game_id)]
        pa_cur_game = pa_cur_game.sort_values(['pa_seq_for_pitcher']).tail(1)
        Xg = self._make_design_matrix_for_game(
            pitches_hist[pitches_hist['pitcher_id']==pitcher_id],
            pa_hist[pa_hist['pitcher_id']==pitcher_id],
            games,
            pitches_cur_game[(pitches_cur_game['pitcher_id']==pitcher_id)&(pitches_cur_game['game_id']==game_id)],
            pa_cur_game
        )
        feats = self.num_features + self.cat_features
        Xg = Xg[feats].copy()
        Xg[self.cat_features] = Xg[self.cat_features].astype("string").fillna("UNK")
        Xg[self.num_features] = Xg[self.num_features].astype(float)
        return float(self.pipeline.predict(Xg)[0])

# ---------------------- pybaseball I/O ----------------------
def mlbam_id_from_name(full_name: str) -> int:
    parts = full_name.strip().split()
    first, last = parts[0], " ".join(parts[1:])
    df = playerid_lookup(last, first).dropna(subset=['key_mlbam']).sort_values(['mlb_played_last','mlb_played_first'])
    return int(df.iloc[-1]['key_mlbam'])

def pull_statcast_pitcher_all_years(mlbam_id: int, start_year: int = 2015) -> pd.DataFrame:
    frames = []
    for y in range(start_year, pd.Timestamp.today().year + 1):
        try:
            df = statcast_pitcher(f"{y}-03-01", f"{y}-11-30", mlbam_id)
            if not df.empty:
                frames.append(df)
        except Exception:
            pass
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

def build_inputs_from_statcast(sc: pd.DataFrame):
    if sc.empty:
        raise ValueError("Statcast DataFrame is empty.")
    sc = sc.copy()
    sc['game_date'] = pd.to_datetime(sc['game_date'])

    def get_series(df, name, fill=np.nan):
        return df[name] if name in df.columns else pd.Series(fill, index=df.index)

    pitches_hist = pd.DataFrame({
        'game_id'     : sc['game_pk'],
        'pitcher_id'  : sc['pitcher'],
        'pa_id'       : sc['game_pk'].astype(str) + '_' + sc['at_bat_number'].astype(str),
        'pitch_number': sc['pitch_number'],
        'pitch_type'  : get_series(sc, 'pitch_type'),
        'spin_rate'   : get_series(sc, 'release_spin_rate'),
        'launch_speed': get_series(sc, 'launch_speed'),
        'is_walk'     : sc['events'].isin(['walk','hit_by_pitch']).astype(int) if 'events' in sc.columns else 0
    })

    last_pitch = sc.sort_values(['game_pk','at_bat_number','pitch_number']) \
                   .groupby(['game_pk','at_bat_number'], as_index=False).tail(1).copy()

    if 'batting_order' in last_pitch.columns:
        def order_spot(x):
            try: return int(x) // 100
            except Exception: return np.nan
        last_pitch['bat_order_spot'] = last_pitch['batting_order'].apply(order_spot)
    else:
        last_pitch['bat_order_spot'] = np.nan

    is_home_pitcher = last_pitch['inning_topbot'].eq('Top') if 'inning_topbot' in last_pitch.columns else False
    last_pitch['opponent_team_id'] = np.where(
        is_home_pitcher,
        get_series(last_pitch, 'away_team'),
        get_series(last_pitch, 'home_team')
    )

    pitches_per_pa = sc.groupby(['game_pk','at_bat_number'])['pitch_number'].count().rename('pitches_in_pa')
    last_pitch = last_pitch.merge(pitches_per_pa, on=['game_pk','at_bat_number'], how='left')

    post_bat = get_series(last_pitch, 'post_bat_score', 0)
    bat_score = get_series(last_pitch, 'bat_score', 0)
    fld_score = get_series(last_pitch, 'fld_score', 0)
    inning   = get_series(last_pitch, 'inning', 1)
    outs_up  = get_series(last_pitch, 'outs_when_up', 0)

    if 'venue_name' in last_pitch.columns:
        park_series = last_pitch['venue_name']
    elif 'home_team' in last_pitch.columns:
        park_series = last_pitch['home_team']
    else:
        park_series = last_pitch['game_pk'].astype(str)

    pa_hist = pd.DataFrame({
        'game_id'            : last_pitch['game_pk'],
        'pitcher_id'         : last_pitch['pitcher'],
        'pa_id'              : last_pitch['game_pk'].astype(str) + '_' + last_pitch['at_bat_number'].astype(str),
        'pa_seq_for_pitcher' : last_pitch.groupby(['game_pk','pitcher']).cumcount() + 1,
        'batter_id'          : get_series(last_pitch, 'batter'),
        'batter_hand'        : get_series(last_pitch, 'stand'),
        'batting_order_spot' : last_pitch['bat_order_spot'],
        'pitches_in_pa'      : last_pitch['pitches_in_pa'],
        'runs_scored'        : (post_bat - bat_score).fillna(0),
        'park_id'            : park_series,
        'opponent_team_id'   : last_pitch['opponent_team_id'],
        'starter_hand'       : get_series(last_pitch, 'p_throws'),
        'score_diff'         : (bat_score - fld_score).fillna(0),
        'leverage_index_proxy': (
            1
            + (pd.to_numeric(inning, errors='coerce').fillna(1).clip(upper=9) / 9.0)
            + (pd.to_numeric(outs_up, errors='coerce').fillna(0) / 3.0)
            + ((bat_score - fld_score).abs().replace(0, np.nan) ** (-0.5)).replace([np.inf, -np.inf, np.nan], 0)
        )
    })

    games = pd.DataFrame({
        'game_id'  : last_pitch['game_pk'],
        'game_date': get_series(last_pitch, 'game_date'),
        'park_id'  : park_series
    }).drop_duplicates()

    games['game_date'] = pd.to_datetime(games['game_date'])
    return pitches_hist, pa_hist, games

# ---------------- End-to-end + one-line features ----------------
def predict_next_H_from_name(full_name: str, H: int = 3):
    pid = mlbam_id_from_name(full_name)
    sc = pull_statcast_pitcher_all_years(pid, start_year=2015)
    pitches_hist, pa_hist, games = build_inputs_from_statcast(sc)

    latest_gid = (pa_hist.loc[pa_hist['pitcher_id']==pid]
                  .merge(games[['game_id','game_date']], on='game_id', how='left')
                  .sort_values('game_date').iloc[-1]['game_id'])

    model = RunExpectancyNextH(H=H).fit(pitches_hist, pa_hist, games)
    re_next_H = model.predict_next_H_runs(
        pitcher_id=pid,
        game_id=latest_gid,
        pitches_hist=pitches_hist,
        pa_hist=pa_hist,
        games=games,
        pitches_cur_game=pitches_hist[pitches_hist['game_id']==latest_gid],
        pa_cur_game=pa_hist[(pa_hist['game_id']==latest_gid)&(pa_hist['pitcher_id']==pid)]
    )

    print(
        "Features: spin-rate deltas/trend · in-game HH% & BB% · recent RP/BF (3,7) + rest · "
        f"TTO & pitch count · upcoming same-hand/top-3 (next {H}) · score_diff & leverage."
    )

    return pid, latest_gid, float(re_next_H)

# -------------------- Example run --------------------
if __name__ == "__main__":
    name = "Tarik Skubal"   # change or pass via CLI
    pid, gid, re3 = predict_next_H_from_name(name, H=3)
    print(f"MLBAM id: {pid}")
    print(f"game_id:  {gid}")
    print(f"Expected runs next 3 batters: {re3:.3f}")


# In[43]:


# outing_stats_no_outs.py
# pip install pybaseball pandas numpy
from pybaseball import playerid_lookup, statcast_pitcher
import pandas as pd
import numpy as np

def mlbam_id_from_name(full_name: str) -> int:
    parts = full_name.strip().split()
    first, last = parts[0], " ".join(parts[1:])
    df = playerid_lookup(last, first).dropna(subset=['key_mlbam']).sort_values(['mlb_played_last','mlb_played_first'])
    return int(df.iloc[-1]['key_mlbam'])

def pull_statcast_pitcher_all_years(mlbam_id: int, start_year: int = 2015) -> pd.DataFrame:
    frames = []
    for y in range(start_year, pd.Timestamp.today().year + 1):
        try:
            df = statcast_pitcher(f"{y}-01-01", f"{y}-12-31", mlbam_id)
            if not df.empty:
                frames.append(df)
        except Exception:
            pass
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

def _last_pitch_pa(sc_game: pd.DataFrame) -> pd.DataFrame:
    return (
        sc_game.sort_values(['game_pk','at_bat_number','pitch_number'])
               .groupby(['game_pk','at_bat_number'], as_index=False).tail(1)
    )

def _ip_to_str(ip_float: float) -> str:
    outs = int(round(ip_float * 3))
    return f"{outs//3}.{outs%3}"

def summarize_pitcher_outing(sc_all: pd.DataFrame, pitcher_id: int, game_id=None):
    if sc_all.empty:
        return {}, pd.DataFrame(), None

    sc_all = sc_all.copy()
    sc_all['game_date'] = pd.to_datetime(sc_all['game_date'])

    # choose game: latest by date if not provided
    if game_id is None:
        rows = sc_all[sc_all['pitcher'] == pitcher_id].copy()
        if rows.empty:
            return {}, pd.DataFrame(), None
        game_id = rows.sort_values('game_date').iloc[-1]['game_pk']

    sc_game = sc_all[(sc_all['pitcher'] == pitcher_id) & (sc_all['game_pk'] == game_id)].copy()
    if sc_game.empty:
        return {}, pd.DataFrame(), game_id

    total_pitches = len(sc_game)
    unique_batters = sc_game['batter'].nunique() if 'batter' in sc_game.columns else np.nan

    lastp = _last_pitch_pa(sc_game)
    ev = lastp['events'].fillna('')
    hits_mask = ev.isin(['single','double','triple','home_run'])
    walks_mask = ev.eq('walk')
    hbp_mask   = ev.eq('hit_by_pitch')
    k_mask     = ev.isin(['strikeout','strikeout_double_play'])
    hr_mask    = ev.eq('home_run')

    runs_this_pa = (lastp.get('post_bat_score', 0) - lastp.get('bat_score', 0)).fillna(0).astype(int)

    # total IP from outs_on_pitch across the outing (kept for the overall line)
    outs_on_pitch = lastp.get('outs_on_pitch', sc_game.get('outs_on_pitch', pd.Series(0, index=lastp.index))).fillna(0)
    ip_float = float(outs_on_pitch.sum()/3.0)

    line = dict(
        Pitches=int(total_pitches),
        BattersFaced=int(unique_batters) if not pd.isna(unique_batters) else int(len(lastp)),
        IP=float(f"{ip_float:.3f}"),   # numeric
        IP_str=_ip_to_str(ip_float),   # baseball notation (e.g., "3.1")
        R=int(runs_this_pa.sum()),
        H=int(hits_mask.sum()),
        BB=int(walks_mask.sum()),
        HBP=int(hbp_mask.sum()),
        SO=int(k_mask.sum()),
        HR=int(hr_mask.sum())
    )

    # per-inning breakdown WITHOUT outs/IP
    inning_df = (
        pd.DataFrame({
            'inning': lastp['inning'],
            'events': ev,
            'runs_in_pa': runs_this_pa,
        })
        .assign(
            H=lambda d: d['events'].isin(['single','double','triple','home_run']).astype(int),
            BB=lambda d: (d['events'] == 'walk').astype(int),
            HBP=lambda d: (d['events'] == 'hit_by_pitch').astype(int),
            SO=lambda d: d['events'].isin(['strikeout','strikeout_double_play']).astype(int),
            HR=lambda d: (d['events'] == 'home_run').astype(int),
        )
        .groupby('inning', as_index=False)
        .agg(R=('runs_in_pa','sum'), H=('H','sum'), BB=('BB','sum'),
             HBP=('HBP','sum'), SO=('SO','sum'), HR=('HR','sum'),
             PA=('events','count'))
        .sort_values('inning')
    )

    return line, inning_df, game_id

if __name__ == "__main__":
    name = "Tarik Skubal"
    pid = mlbam_id_from_name(name)
    sc = pull_statcast_pitcher_all_years(pid, start_year=2015)

    line, inning_df, gid = summarize_pitcher_outing(sc, pid, game_id=None)
    print(f"Pitcher: {name} (MLBAM {pid}) | game_id: {gid}")
    print("\nOuting line:")
    print(line)
    print("\nPer-inning breakdown:")
    print(inning_df.to_string(index=False) if not inning_df.empty else "No inning data.")

