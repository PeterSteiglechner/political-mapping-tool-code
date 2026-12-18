#%% -----------------------------------------------------------------------
# Aggregate vs. individual voter-voter maps
# (manuscript: "Individual and aggregate socio-political maps", part 1)
#
# Each group's mean voter-voter distance profile (21 distances) is correlated:
#   within  : same group, wave 1 vs wave 2   -> is the profile stable over time?
#   between : different groups, wave 1 only  -> is the profile shared across groups?
# Levels: random group of the sample > left/moderate/right > party supporters > individuals.
# Group levels are subsampled to a common size so the levels are comparable.
#%% -----------------------------------------------------------------------
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from consts import labels3, partiesVars
hugefs, bigfs, smallfs, tinyfs = 11, 9,8,7

plt.rcParams.update({"font.size":bigfs})
plt.rcParams.update({"figure.figsize":(16/2.54, 9/2.54)})
plt.rcParams.update({"xtick.labelsize":smallfs})
plt.rcParams.update({"ytick.labelsize":smallfs})


#%% ---- settings --------------------------------------------------------
P_PARTICIPANTS = "processed_data/PM_processed_participant_anonymised.csv"
P_DIFFERENCES = "processed_data/PM_processed_differences_anonymised.csv"
FIG_PATH = "figs/aggVsindiv_voter-voter_correlations.png"

SEED = 42
N_REP = 1000             # random draws for the group levels
N_BOOT_IND = 1000        # participant bootstraps for the individual level
N_VIOLIN_PAIRS = 20_000 # person pairs shown in the violin (all pairs are used for the mean)

rng = np.random.default_rng(SEED)

#%% ---- 1. data: participant x voter-pair matrix per wave ---------------
df_p = pd.read_csv(P_PARTICIPANTS).query("excl_time == 0")
# df_p = df_p.loc[(df_p.excl_time==0) & (df_p.excl_training==0)].copy()

df_p_w1 = df_p[df_p.wave == 1].set_index("id").copy()
ids_both = np.intersect1d(df_p_w1.index, df_p.loc[df_p.wave == 2, "id"])

# group membership is fixed by wave-1 answers (tertile cuts from the full wave-1 sample)
lr_cuts = df_p_w1["lr"].quantile([1/3, 2/3]).to_numpy()
df_p_w1["lr_label"] = pd.cut(df_p_w1["lr"], [-np.inf, *lr_cuts, np.inf],
                        labels=labels3, include_lowest=True)

df_diff = (pd.read_csv(P_DIFFERENCES)
        .merge(df_p[["id", "wave", "excl_time", "excl_training"]], on=["id", "wave"], validate="m:1"))   # drops excluded
df_diff = df_diff.loc[(df_diff.excl_time==0) & (df_diff.excl_training==0)].copy()
df_diff = df_diff[df_diff.id.isin(ids_both) & df_diff.dot1.isin(partiesVars) & df_diff.dot2.isin(partiesVars)].copy()
df_diff["pair"] = ["-".join(sorted(p)) for p in zip(df_diff.dot1, df_diff.dot2)]      # canonical pair name

wide = df_diff.pivot_table(index="id", columns=["wave", "pair"], values="pixel_dist").dropna()
W1, W2 = wide[1].to_numpy(), wide[2].to_numpy()                        # (participants x 21)
assert wide[1].columns.equals(wide[2].columns) and W1.shape[1] == 21
attrs = df_p_w1.loc[wide.index, ["lr_label", "party_close"]]
print(f"N for this analysis: {len(attrs)}")

members = {  # positions (rows of W1/W2) of each group's participants
    "lr":    {g: np.flatnonzero(attrs.lr_label.to_numpy() == g) for g in labels3},
    "party": {p: np.flatnonzero(attrs.party_close.to_numpy() == p) for p in partiesVars},
}
N_MIN = 50  
removed =  {p: len(m) for p, m in members["party"].items() if len(m)<=N_MIN}
print("removed: ", removed)
members["party"] =  {p: m for p, m in members["party"].items() if len(m)>N_MIN}
N_GROUP = min(len(ix) for ix in members["party"].values())             # common group size
print(f"{len(W1)} participants with both waves; group size for group levels: {N_GROUP}")

#%% ---- 2. group levels (sample groups, left/moderate/right, parties) ----
def corr(a, b):
    return np.corrcoef(a, b)[0, 1]

def group_stats(level, groups, rep):
    """Within- (wave 1 vs 2) and between-group (wave 1) profile correlations."""
    rows = [(level, "within", name, "", rep, corr(W1[ix].mean(0), W2[ix].mean(0)))
            for name, ix in groups.items()]
    rows += [(level, "between", a, b, rep, corr(W1[ia].mean(0), W1[ib].mean(0)))
             for (a, ia), (b, ib) in combinations(groups.items(), 2)]
    return rows

rows = []
for rep in range(N_REP):
    pick = rng.choice(len(W1), 2 * N_GROUP, replace=False)
    rows += group_stats("sample", {"A": pick[:N_GROUP], "B": pick[N_GROUP:]}, rep)
    for level, groups in members.items():
        sub = {k: rng.choice(ix, N_GROUP, replace=False) for k, ix in groups.items()}
        rows += group_stats(level, sub, rep)

res = pd.DataFrame(rows, columns=["level", "kind", "g1", "g2", "rep", "r"])

# summary: mean over groups/pairs within a draw, then mean and 95% range across draws
per_rep = res.groupby(["level", "kind", "rep"])["r"].mean()
summary = {key: (s.mean(), *s.quantile([.025, .975]))
           for key, s in per_rep.groupby(level=["level", "kind"])}
# light dots: one per group (within) / group pair (between)
dots = (res[res.level.isin(["lr", "party"])]
        .groupby(["level", "kind", "g1", "g2"])["r"].mean().reset_index())

#%% ---- 3. individual level ---------------------------------------------
n = len(W1)
within_ind = np.array([corr(a, b) for a, b in zip(W1, W2)])
R = np.corrcoef(W1)
between_ind = R[np.triu_indices_from(R, k=1)]

def mean_pairs(idx):                       # mean r over resampled person pairs (no self-pairs)
    keep = np.triu(idx[:, None] != idx[None, :], k=1)
    return np.nanmean(R[np.ix_(idx, idx)][keep])

boot_w = [np.nanmean(within_ind[rng.integers(0, n, n)]) for _ in range(N_BOOT_IND)]
boot_b = [mean_pairs(rng.integers(0, n, n)) for _ in range(N_BOOT_IND)]
summary[("ind", "within")]  = (np.nanmean(within_ind),  *np.nanpercentile(boot_w, [2.5, 97.5]))
summary[("ind", "between")] = (np.nanmean(between_ind), *np.nanpercentile(boot_b, [2.5, 97.5]))
violin = {"within": within_ind[~np.isnan(within_ind)],
          "between": rng.choice(between_ind[~np.isnan(between_ind)], N_VIOLIN_PAIRS, replace=False)}

print(pd.DataFrame(summary, index=["mean", "lo", "hi"]).T.round(2))   # numbers for the text

#%% ---- 4. figure ---------------------------------------------------------
LEVELS = ["sample", "lr", "party", "ind"]
XLABELS = ["random\ngroups", "left/moderate/\nright", "by party\nsupport", "individual"]
KINDS = ["within", "between"]
OFFSET = {"within": -0.2, "between": 0.2}
COLOR = {"within": "#d95f02", "between": "#7570b3"}
LEGEND = {"within": "within-group across waves", "between": "between groups (wave 1)"}

fig, ax = plt.subplots(figsize=(12/2.54, 5/2.54))
for i in (1, 3):                                            # alternating background bands
    ax.axvspan(i - 0.5, i + 0.5, color="gainsboro", lw=0, zorder=0)
ax.axhline(0, color="k", lw=0.4, ls=":", zorder=1)

for i, level in enumerate(LEVELS):
    for kind in KINDS:
        x0, col = i + OFFSET[kind], COLOR[kind]
        if level == "ind":                                   # distribution over individuals
            body = ax.violinplot(violin[kind], positions=[x0], widths=0.35,
                                 showextrema=False)["bodies"][0]
            body.set(facecolor="none", edgecolor=col, alpha=0.5, linewidth=0.8)
        elif level != "sample":                              # one dot per group (pair)
            y = dots.query("level == @level and kind == @kind")["r"].to_numpy()
            ax.scatter(x0 + rng.uniform(-0.1, 0.1, len(y)), y, s=10, color=col,
                       alpha=0.5, lw=0, zorder=2, clip_on=False)
        m, lo, hi = summary[(level, kind)]
        ax.errorbar(x0, m, yerr=[[m - lo], [hi - m]], fmt="-o", ms=5, lw=1,
                    color=col, zorder=3, clip_on=False)

ax.set_xlim(-0.5, 3.5)
ax.set_ylim(ax.get_ylim()[0], 1)
ax.set_xticks(range(4), XLABELS)
ax.set_ylabel("voter–voter distance\ncorrelation")
ax.spines[["top", "right"]].set_visible(False)
ax.legend([Line2D([], [], marker="o", ls="none", ms=5, color=COLOR[k]) for k in KINDS],
          [LEGEND[k] for k in KINDS], frameon=False, fontsize=smallfs,
          loc="best", handletextpad=0.05)
fig.subplots_adjust(bottom=0.25, left=0.17, top=0.95, right=0.99)
plt.savefig(FIG_PATH, dpi=600)
# %%
