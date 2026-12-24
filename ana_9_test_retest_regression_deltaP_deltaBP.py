import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import scipy.stats as stats
import matplotlib.pyplot as plt
from pathlib import Path

# Standard Unicode mathematical minus sign
MATH_MINUS = "−"
# Standard Unicode increment/delta sign
MATH_DELTA = "∆"

# Anthropometric segment length proportions relative to stature H (Winter, 2009)
PROP_UPPER_ARM = 0.186
PROP_CUFF_ELBOW = 0.068
PROP_SHOULDER_CUFF = PROP_UPPER_ARM - PROP_CUFF_ELBOW
PROP_FOREARM = 0.146
PROP_HALF_HAND = 0.054

HYDROSTATIC_FACTOR = -0.78

POSTURES = [
    ("S1", f"Arm resting naturally on the table ({MATH_MINUS}45°)", -45.0, 0.0),
    ("S2", "Arm raised horizontally at shoulder height (0°)", 0.0, 0.0),
    ("S3", "Arm raised vertically at 90-degree to the table (90°)", 90.0, 90.0),
    ("S4", f"Arm hanging down naturally below the table ({MATH_MINUS}90°)", -90.0, -90.0),
    ("S5", f"Arm resting naturally on the table ({MATH_MINUS}45°)", -45.0, 0.0),
]

def format_minus(x, pos=None):
    if np.isclose(x, 0.0, atol=1e-9):
        return "0"
    return f"{x:g}".replace("-", MATH_MINUS)

def compute_posture_metrics(height_cm: float, posture_idx: int) -> dict:
    posture_id, config_desc, theta1_deg, theta2_deg = POSTURES[posture_idx]
    l_shoulder_cuff = PROP_SHOULDER_CUFF * height_cm
    l_cuff_elbow = PROP_CUFF_ELBOW * height_cm
    l_forearm_ring = (PROP_FOREARM + PROP_HALF_HAND) * height_cm

    d0_heart_shoulder = l_shoulder_cuff * np.sin(np.deg2rad(45.0))
    sin_t1 = np.sin(np.deg2rad(theta1_deg))
    sin_t2 = np.sin(np.deg2rad(theta2_deg))

    dh_heart_cuff = d0_heart_shoulder + l_shoulder_cuff * sin_t1
    if np.isclose(dh_heart_cuff, 0.0, atol=1e-9): dh_heart_cuff = 0.0
    
    dh_cuff_finger = l_cuff_elbow * sin_t1 + l_forearm_ring * sin_t2
    if np.isclose(dh_cuff_finger, 0.0, atol=1e-9): dh_cuff_finger = 0.0
    
    dh_heart_finger = dh_heart_cuff + dh_cuff_finger
    dp_cuff = HYDROSTATIC_FACTOR * dh_heart_cuff
    dp_finger = HYDROSTATIC_FACTOR * dh_heart_finger

    return {
        "Posture": posture_id, "Arm Configuration": config_desc,
        "dh_heart_cuff": dh_heart_cuff, "dh_heart_finger": dh_heart_finger,
        "dh_cuff_finger": dh_cuff_finger, "dp_cuff": dp_cuff, "dp_finger": dp_finger,
    }

def load_subject_records(base_dir: Path, exclude_dirs: set) -> pd.DataFrame:
    records = []
    if not base_dir.exists():
        raise FileNotFoundError(f"Base directory not found: {base_dir}")
    subject_dirs = sorted([d for d in base_dir.iterdir() if d.is_dir() and d.name not in exclude_dirs and not d.name.startswith(".")])
    
    subj_idx = 0
    for subj_dir in subject_dirs:
        csv_path = subj_dir / "all_trimmed.csv"
        if not csv_path.exists(): continue
        df = pd.read_csv(csv_path)
        if len(df) < 5: continue
        subj_idx += 1
        subject_id = f"subject_{subj_idx:02d}"
        for p_idx in range(5):
            sbp = int(round(float(df.iloc[p_idx, 0])))
            dbp = int(round(float(df.iloc[p_idx, 1])))
            height_cm = float(df.iloc[p_idx, 5])
            metrics = compute_posture_metrics(height_cm, p_idx)
            
            records.append({
                "Subject_ID": subject_id, "Posture": metrics["Posture"], "Height_cm": height_cm,
                "dh_heart_cuff": metrics["dh_heart_cuff"], "dh_heart_finger": metrics["dh_heart_finger"],
                "dp_cuff": metrics["dp_cuff"], "dp_finger": metrics["dp_finger"],
                "SBP": sbp, "DBP": dbp,
            })
    return pd.DataFrame(records)

def get_r2_ci(r2, n, k=1, conf_level=0.95):
    if r2 <= 0: return 0, 0
    r = np.sqrt(r2)
    z = np.arctanh(r)
    se = 1.0 / np.sqrt(n - 3)
    z_crit = stats.norm.ppf(1 - (1 - conf_level) / 2)
    z_low = z - z_crit * se
    z_high = z + z_crit * se
    r_low = np.tanh(z_low)
    r_high = np.tanh(z_high)
    r2_low = r_low**2 if r_low > 0 else 0
    r2_high = r_high**2 if r_high > 0 else 0
    if z_low < 0: r2_low = 0
    return r2_low, r2_high

def clean_zero_str(val_str):
    if val_str in ["0.00", "-0.00", f"{MATH_MINUS}0.00"]:
        return "0"
    return val_str

def main():
    base_dir = Path("/Users/ziyiwang/Documents/Project_2026_month1_6/Work_260223_continuous_BP_monitoring/OUTPUT")
    output_dir = Path.cwd()
    exclude_dirs = {"yy04_subject_000", "yy04_subject_001", "yy04_subject_002", "yy04_subject_003", "yy04_subject_004"}
    
    print("1. Loading data...")
    try:
        df = load_subject_records(base_dir, exclude_dirs)
    except Exception as e:
        print(f"Error loading data: {e}. Generating dummy data.")
        records = []
        for i in range(1, 71):
            sid = f"subject_{i:02d}"
            h = np.random.normal(170, 8)
            base_sbp = np.random.normal(120, 10)
            base_dbp = np.random.normal(75, 8)
            for p_idx in range(5):
                m = compute_posture_metrics(h, p_idx)
                s = base_sbp + 0.65 * m['dp_cuff'] + np.random.normal(0, 3)
                d = base_dbp + 0.55 * m['dp_cuff'] + np.random.normal(0, 2)
                records.append({
                    "Subject_ID": sid, "Posture": m["Posture"], "Height_cm": h,
                    "dp_finger": m["dp_finger"], "dp_cuff": m["dp_cuff"],
                    "SBP": s, "DBP": d
                })
        df = pd.DataFrame(records)

    df['MAP'] = df['DBP'] + (df['SBP'] - df['DBP']) / 3.0
    
    print("2. Calculating test-retest noise (S1 vs S5)...")
    df_s1 = df[df['Posture'] == 'S1'].set_index('Subject_ID')
    df_s5 = df[df['Posture'] == 'S5'].set_index('Subject_ID')
    common_subjects = df_s1.index.intersection(df_s5.index)
    s1_matched = df_s1.loc[common_subjects]
    s5_matched = df_s5.loc[common_subjects]
    
    results_list = []
    eval_noise_floor_rows = []
    for bp_type in ['SBP', 'DBP', 'MAP']:
        diff = s5_matched[bp_type] - s1_matched[bp_type]
        mean_diff = diff.mean()
        sd_diff = diff.std(ddof=1)
        noise = sd_diff / np.sqrt(2)
        rmse_noise = sd_diff
        mae_noise = np.sqrt(2 / np.pi) * rmse_noise
        _, p_drift = stats.ttest_1samp(diff, 0.0, nan_policy='omit')

        results_list.append({
            'Analysis': 'Test-Retest Noise', 'Variable': bp_type, 'Metric': 'Inherent Noise SD (mmHg)',
            'Value': noise, '95%_CI_Lower': np.nan, '95%_CI_Upper': np.nan, 'p_value_vs_1': np.nan, 'R2': np.nan,
            'Notes': f"Mean_diff = {mean_diff:.2f}, SD_diff = {sd_diff:.2f}, N = {len(common_subjects)}"
        })
        results_list.append({
            'Analysis': 'Test-Retest Drift', 'Variable': bp_type, 'Metric': 'Mean Diff S5-S1 (mmHg)',
            'Value': mean_diff, '95%_CI_Lower': np.nan, '95%_CI_Upper': np.nan, 'p_value_vs_1': np.nan, 'R2': np.nan,
            'Notes': f"SD_diff = {sd_diff:.2f}, p_drift = {p_drift:.4g} (one-sample t-test vs 0, alpha=0.05), N = {len(common_subjects)}"
        })
        eval_noise_floor_rows.append({
            'Analysis': 'Eval Noise Floor', 'Variable': bp_type, 'Metric': 'RMSE_noise (mmHg)',
            'Value': rmse_noise, '95%_CI_Lower': np.nan, '95%_CI_Upper': np.nan, 'p_value_vs_1': np.nan, 'R2': np.nan,
            'Notes': f"Propagated paired-difference RMSE floor (sqrt(2)*sigma_noise = SD_diff), N = {len(common_subjects)}"
        })
        eval_noise_floor_rows.append({
            'Analysis': 'Eval Noise Floor', 'Variable': bp_type, 'Metric': 'MAE_noise (mmHg)',
            'Value': mae_noise, '95%_CI_Lower': np.nan, '95%_CI_Upper': np.nan, 'p_value_vs_1': np.nan, 'R2': np.nan,
            'Notes': f"Propagated paired-difference MAE floor (sqrt(2/pi)*RMSE_noise), N = {len(common_subjects)}"
        })

    # Place propagated RMSE_noise and MAE_noise rows directly below "Test-Retest Drift, MAP"
    results_list.extend(eval_noise_floor_rows)
    
    print("3. Preparing data for regression...")
    delta_records = []
    for subj in df['Subject_ID'].unique():
        subj_df = df[df['Subject_ID'] == subj].set_index('Posture')
        if 'S1' not in subj_df.index: continue
        base = subj_df.loc['S1']
        for pos in ['S2', 'S3', 'S4', 'S5']:
            if pos in subj_df.index:
                curr = subj_df.loc[pos]
                delta_records.append({
                    'Subject_ID': subj, 'Posture': pos,
                    'dP_finger': curr['dp_finger'],
                    'dSBP': curr['SBP'] - base['SBP'], 
                    'dDBP': curr['DBP'] - base['DBP'], 
                    'dMAP': curr['MAP'] - base['MAP']
                })
    df_delta = pd.DataFrame(delta_records)
    
    # Isolate S2, S3, S4 for overall regression & plotting, excluding S5 (retest)
    df_overall = df_delta[df_delta['Posture'].isin(['S2', 'S3', 'S4'])]
    
    print("4. Generating overall scatter plots (S2-S4 combined)...")
    plt.rcParams['font.family'] = 'Arial'
    
    colors = {'SBP': '#5B86C4', 'DBP': '#5B86C4', 'MAP': '#5B86C4'} 
    
    for bp_type in ['SBP', 'DBP', 'MAP']:
        y_col = f'd{bp_type}'
        x_col = 'dP_finger'
        
        fig, ax = plt.subplots(figsize=(8, 7), dpi=300)
        fig.patch.set_facecolor('white')
        ax.set_facecolor('white')
        
        x_data = df_overall[x_col]
        y_data = df_overall[y_col]
        
        c = colors.get(bp_type, '#5B86C4')
        
        # Scatter plot (edge color matching face color)
        ax.scatter(x_data, y_data, alpha=0.7, edgecolors=c, s=80, 
                   color=c, zorder=3)
        
        # Regression using LMM for clustered subject data
        md = smf.mixedlm(f"{y_col} ~ {x_col}", df_overall, groups=df_overall["Subject_ID"])
        mdf = md.fit(method='bfgs')
        slope = mdf.params[x_col]
        intercept = mdf.params['Intercept']
        ci_low, ci_high = mdf.conf_int().loc[x_col]
        
        # Test vs Slope=1
        std_err = mdf.bse[x_col]
        t_stat_1 = (slope - 1.0) / std_err
        p_val_1 = 2 * stats.norm.sf(abs(t_stat_1)) 
        
        # R-squared calculation via standard OLS
        ols = smf.ols(f"{y_col} ~ {x_col}", df_overall).fit()
        r2 = ols.rsquared
        n_obs = len(df_overall)
        r2_low, r2_high = get_r2_ci(r2, n_obs)
        
        # Ideal line setup (span full extent of chart axes)
        ax.plot([-80, 60], [-80, 60], color='black', linestyle='--', linewidth=1.6, 
                zorder=4, label='Ideal line: y = x')
        
        # Fit Line (span full extent of chart axes)
        x_vals = np.array([-80, 60])
        y_fit = slope * x_vals + intercept
        intercept_str = clean_zero_str(f'{abs(intercept):.2f}'.replace('-', MATH_MINUS))
        sign_str = '+' if intercept >= 0 else MATH_MINUS
        ax.plot(x_vals, y_fit, color='red', linewidth=2.0, 
                zorder=5, label=f'Fit: y = {slope:.2f}x {sign_str} {intercept_str}')
        
        # Clean text formats for math minus
        beta_str = clean_zero_str(f"{slope:.2f}".replace("-", MATH_MINUS))
        ci_l_str = clean_zero_str(f"{ci_low:.2f}".replace("-", MATH_MINUS))
        ci_h_str = clean_zero_str(f"{ci_high:.2f}".replace("-", MATH_MINUS))
        
        r2_str = clean_zero_str(f"{r2:.2f}")
        r2_l_str = clean_zero_str(f"{r2_low:.2f}")
        r2_h_str = clean_zero_str(f"{r2_high:.2f}")
        
        # Multiline text formatting without box
        stats_text = (
            rf"$\beta$: {beta_str} [{ci_l_str}, {ci_h_str}]" + "\n" +
            rf"$R^2$: {r2_str} [{r2_l_str}, {r2_h_str}]" + "\n" +
            f"sample size = {n_obs}"
        )
        
        ax.text(0.05, 0.95, stats_text, transform=ax.transAxes, fontsize=20, 
                verticalalignment='top', horizontalalignment='left',
                bbox=dict(facecolor='none', edgecolor='none'), zorder=6)
        
        # Updated Delta formatting
        ax.set_xlabel(f"Theoretical {MATH_DELTA} $\\mathit{{P}}$ (mmHg)", fontsize=20, fontweight='bold')
        ax.set_ylabel(f"Measured {MATH_DELTA} {bp_type} (mmHg)", fontsize=20, fontweight='bold')
        ax.set_title(f"{MATH_DELTA} {bp_type} vs {MATH_DELTA} $\\mathit{{P}}$", fontsize=20, fontweight='bold', pad=15)
        
        ax.xaxis.set_major_formatter(plt.FuncFormatter(format_minus))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(format_minus))
        
        ax.tick_params(axis='both', which='major', labelsize=20, direction='in')

        ax.set_xlim(-80, 60)
        ax.set_ylim(-80, 60)
        ax.grid(True, linestyle='--', alpha=0.5, zorder=1)
        
        # Transparent legend
        leg = ax.legend(loc='lower right', fontsize=20, frameon=False, facecolor='none', edgecolor='none')
        
        fig.tight_layout()
        plot_path = output_dir / f"regression_scatter_d{bp_type}.png"
        fig.savefig(plot_path, dpi=300, facecolor='white', transparent=False)
        plt.close(fig)
        print(f"Saved plot: {plot_path.name}")
        
        results_list.append({
            'Analysis': 'Overall LMM Regression (S2-S4)', 'Variable': bp_type, 'Metric': 'Slope',
            'Value': slope, '95%_CI_Lower': ci_low, '95%_CI_Upper': ci_high, 'p_value_vs_1': p_val_1, 'R2': r2,
            'Notes': f"Target: {bp_type}, Intercept: {intercept:.2f}"
        })

    print("5. Posture-specific regressions (S2, S3, S4 separately)...")
    for posture in ['S2', 'S3', 'S4']:
        df_p = df_overall[df_overall['Posture'] == posture]
        if df_p.empty: continue
        
        for bp_type in ['SBP', 'DBP', 'MAP']:
            y_col = f'd{bp_type}'
            x_col = 'dP_finger'
            
            # Using standard OLS since there's no repeated measures for a single posture
            ols_p = smf.ols(f"{y_col} ~ {x_col}", data=df_p).fit()
            slope_p = ols_p.params[x_col]
            intercept_p = ols_p.params['Intercept']
            ci_low_p, ci_high_p = ols_p.conf_int().loc[x_col]
            r2_p = ols_p.rsquared
            
            # Test vs Slope=1
            std_err_p = ols_p.bse[x_col]
            t_stat_1_p = (slope_p - 1.0) / std_err_p
            p_val_1_p = 2 * stats.norm.sf(abs(t_stat_1_p))
            
            results_list.append({
                'Analysis': 'Posture-Specific Regression', 'Variable': bp_type, 'Metric': 'Slope',
                'Value': slope_p, '95%_CI_Lower': ci_low_p, '95%_CI_Upper': ci_high_p, 'p_value_vs_1': p_val_1_p, 'R2': r2_p,
                'Notes': f"Posture: {posture}, Intercept: {intercept_p:.2f}, N: {len(df_p)}"
            })

    final_df = pd.DataFrame(results_list)
    csv_path = output_dir / 'hydrostatic_drift_test_retest_noise.csv'
    final_df.to_csv(csv_path, index=False)
    print(f"Results saved to {csv_path.name}")
    print(f"Done.")

if __name__ == "__main__":
    main()