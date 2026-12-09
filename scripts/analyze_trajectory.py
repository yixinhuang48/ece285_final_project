from pathlib import Path
import pandas as pd

RESULTS_DIR = Path('results/trajectory')
TOL = 1e-6

def analyze_proposition2(df):
    rows = []
    metrics = ["cvar95_raw", "cvar99_raw",
               "cvar95_anom", "cvar99_anom"]

    for steps, group in df.groupby("steps"):
        for metric in metrics:
            pivot = group.pivot(index="t", columns="seed", values=metric)
            pivot = pivot.sort_index(ascending=False)
            if pivot.isna().any().any() or pivot.shape[1] < 3:
                raise ValueError("Incomplete seed trajectories")
            changes = pivot.diff().iloc[1:]
            for t_from, (t_to, delta) in zip(pivot.index[:-1], changes.iterrows()):
                mean = delta.mean()
                spread = delta.std(ddof=1)
                rows.append(dict(steps=steps, metric=metric,
                    t_from=t_from, t_to=t_to, mean_change=mean,
                    seed_spread=spread,
                    violation=bool(mean < -max(spread, TOL))))

    transitions = pd.DataFrame(rows)
    violations = transitions[transitions.violation].copy()
    summary = transitions.groupby(["steps", "metric"]).agg(
        transitions=("violation", "size"),
        violations=("violation", "sum"),
        largest_decrease=("mean_change", "min"),
    ).reset_index()
    summary["violation_pct"] = 100 * summary.violations / summary.transitions
    transitions.to_csv(RESULTS_DIR / "prop2_transitions.csv", index=False)
    violations.to_csv(RESULTS_DIR / "prop2_violations.csv", index=False)
    summary.to_csv(RESULTS_DIR / "prop2_summary.csv", index=False)
    print("\nProposition 2 analysis:")
    print(summary.round(5).to_string(index=False))

def main():
    df = pd.read_csv(RESULTS_DIR / 'trajectory_all.csv')
    real = pd.read_csv(RESULTS_DIR / 'real_validation.csv').iloc[0]
    metrics = [m for m in real.index if m in df.columns]
    agg = df.groupby(['steps', 't', 'sigma'])[metrics].mean().reset_index()
    rows = []
    for steps, g in agg.groupby('steps'):
        g = g.sort_values('t', ascending=False)
        for m in metrics:
            low = g.loc[g[m].idxmin()]
            final = g.loc[g.t == 0, m].item()
            delta = g[m].diff().dropna()
            rows.append(dict(steps=steps, metric=m, t_min=low.t,
                sigma_min=low.sigma, minimum=low[m], final=final,
                real=real[m], suppression_pct=100*(1-low[m]/real[m]),
                recovery_pct=100*(final/low[m]-1),
                final_error_pct=100*(final/real[m]-1),
                increases=int((delta>TOL).sum()), transitions=len(delta),
                max_increase=max(0,delta.max())))
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / 'trajectory_analysis.csv', index=False)
    common = agg[agg.steps==50].merge(agg[agg.steps==1000], on='t', suffixes=('_50','_1000'))
    agreement = pd.DataFrame([dict(metric=m, shared_timesteps=len(common),
        mae=(common[m+'_50']-common[m+'_1000']).abs().mean()) for m in metrics])
    agreement.to_csv(RESULTS_DIR / 'trajectory_agreement.csv', index=False)
    print(out.round(5).to_string(index=False))
    print('\nSchedule agreement:')
    print(agreement.round(5).to_string(index=False))
    analyze_proposition2(df)

if __name__ == '__main__':
    main()
