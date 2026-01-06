import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from scipy.optimize import differential_evolution
import multiprocessing
import warnings
import os
import time
from datetime import datetime
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, PageBreak
from reportlab.pdfgen import canvas
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from io import BytesIO

# GLOBAL_STATE for multiprocessing
GLOBAL_STATE = {}

def _init_worker(models, user_inputs, constraints, target_strength):
    global GLOBAL_STATE
    GLOBAL_STATE['models'] = models
    GLOBAL_STATE['user_inputs'] = user_inputs
    GLOBAL_STATE['constraints'] = constraints
    GLOBAL_STATE['target_strength'] = target_strength

warnings.filterwarnings('ignore')

# ----------------------------
# Constants (CRUSHED STONE SAND II removed)

# ----------------------------
MODEL_INPUT_COLS = [
    'GRADE', 'BLEND', 'SPECIFIED SLUMP', '10 MM - II', '20 MM - II',
    'CEMENT OPC GRADE 43', 'CEMENT OPC GRADE 53', 'CEMENT PPC',
    'FLY ASH', 'GGBS', 'SAND',
    'RMC ADMX - MID PC', 'WATER'
]

INGREDIENT_COLS = [
    '10 MM - II', '20 MM - II', 'CEMENT OPC GRADE 43', 'CEMENT OPC GRADE 53',
    'CEMENT PPC', 'FLY ASH', 'GGBS', 'SAND',
    'RMC ADMX - MID PC', 'WATER'
]

CM_COLS = [
    'CEMENT OPC GRADE 43', 'CEMENT OPC GRADE 53', 'CEMENT PPC',
    'FLY ASH', 'GGBS'
]

# --- MODIFIED: Corrected DENSITY_COLS to include admixture ---
DENSITY_COLS = [
    '10 MM - II', '20 MM - II', 'CEMENT OPC GRADE 43', 'CEMENT OPC GRADE 53',
    'CEMENT PPC', 'FLY ASH', 'GGBS', 'SAND', 'RMC ADMX - MID PC', 'WATER'
]
# --- END MODIFICATION ---

INGREDIENT_COSTS = {
    '10 MM - II': 0.766, '20 MM - II': 0.642, 'CEMENT OPC GRADE 43': 6.252,
    'CEMENT OPC GRADE 53': 5.312, 'CEMENT PPC': 3.906,
    'FLY ASH': 0.361, 'GGBS': 2.82, 'SAND': 0.557, 'RMC ADMX - MID PC': 44.48, 'WATER': 0.0
}

BLEND_MAP = {
    'PPC': 'PPC only', 'PPC+PFA': 'PPC+FA', 'PPC+GGBS': 'PPC+GGBS',
    'OPC': 'OPC only', 'OPC+GGBS': 'OPC + GGBS', 'OPC+PFA': 'OPC + FA',
    'OPC+PFA+GGBS': 'OPC + GGBS + FA', 'PPC+PFA+GGBS': 'PPC + FA + GGBS'
}

# MAX_CM_TABLE, MIN_CM_TABLE, WC_RATIO_RULES, MAX_WATER_RULE same as before
MAX_CM_TABLE = {
    10: {'PPC only': 440, 'PPC+FA': 440, 'PPC+GGBS': 440, 'OPC only': 420, 'OPC + GGBS': 440, 'OPC + FA': 440, 'OPC + GGBS + FA': 440, 'PPC + FA + GGBS': 420},
    15: {'PPC only': 450, 'PPC+FA': 450, 'PPC+GGBS': 450, 'OPC only': 430, 'OPC + GGBS': 460, 'OPC + FA': 460, 'OPC + GGBS + FA': 460, 'PPC + FA + GGBS': 450},
    20: {'PPC only': 470, 'PPC+FA': 490, 'PPC+GGBS': 490, 'OPC only': 450, 'OPC + GGBS': 490, 'OPC + FA': 490, 'OPC + GGBS + FA': 490, 'PPC + FA + GGBS': 470},
    25: {'PPC only': 490, 'PPC+FA': 510, 'PPC+GGBS': 510, 'OPC only': 470, 'OPC + GGBS': 510, 'OPC + FA': 510, 'OPC + GGBS + FA': 510, 'PPC + FA + GGBS': 490},
    30: {'PPC only': 510, 'PPC+FA': 530, 'PPC+GGBS': 530, 'OPC only': 490, 'OPC + GGBS': 530, 'OPC + FA': 530, 'OPC + GGBS + FA': 530, 'PPC + FA + GGBS': 510},
    35: {'PPC only': 520, 'PPC+FA': 540, 'PPC+GGBS': 540, 'OPC only': 510, 'OPC + GGBS': 540, 'OPC + FA': 540, 'OPC + GGBS + FA': 540, 'PPC + FA + GGBS': 520},
    40: {'PPC only': 530, 'PPC+FA': 550, 'PPC+GGBS': 550, 'OPC only': 520, 'OPC + GGBS': 550, 'OPC + FA': 550, 'OPC + GGBS + FA': 550, 'PPC + FA + GGBS': 530},
    45: {'PPC only': 540, 'PPC+FA': 560, 'PPC+GGBS': 560, 'OPC only': 520, 'OPC + GGBS': 560, 'OPC + FA': 560, 'OPC + GGBS + FA': 560, 'PPC + FA + GGBS': 630},
    50: {'PPC only': 550, 'PPC+FA': 570, 'PPC+GGBS': 570, 'OPC only': 520, 'OPC + GGBS': 570, 'OPC + FA': 570, 'OPC + GGBS + FA': 570, 'PPC + FA + GGBS': 550}
}

MIN_CM_TABLE = {
    10: {'PPC only': 200, 'PPC+FA': 260, 'PPC+GGBS': 215, 'OPC only': 170, 'OPC + GGBS': 180, 'OPC + FA': 180, 'OPC + GGBS + FA': 180, 'PPC + FA + GGBS': 280},
    15: {'PPC only': 210, 'PPC+FA': 285, 'PPC+GGBS': 245, 'OPC only': 180, 'OPC + GGBS': 190, 'OPC + FA': 190, 'OPC + GGBS + FA': 190, 'PPC + FA + GGBS': 315},
    20: {'PPC only': 240, 'PPC+FA': 345, 'PPC+GGBS': 295, 'OPC only': 220, 'OPC + GGBS': 230, 'OPC + FA': 230, 'OPC + GGBS + FA': 230, 'PPC + FA + GGBS': 360},
    25: {'PPC only': 260, 'PPC+FA': 375, 'PPC+GGBS': 345, 'OPC only': 240, 'OPC + GGBS': 250, 'OPC + FA': 250, 'OPC + GGBS + FA': 250, 'PPC + FA + GGBS': 395},
    30: {'PPC only': 280, 'PPC+FA': 395, 'PPC+GGBS': 355, 'OPC only': 260, 'OPC + GGBS': 270, 'OPC + FA': 270, 'OPC + GGBS + FA': 270, 'PPC + FA + GGBS': 440},
    35: {'PPC only': 300, 'PPC+FA': 435, 'PPC+GGBS': 415, 'OPC only': 280, 'OPC + GGBS': 290, 'OPC + FA': 290, 'OPC + GGBS + FA': 290, 'PPC + FA + GGBS': 550},
    40: {'PPC only': 350, 'PPC+FA': 520, 'PPC+GGBS': 470, 'OPC only': 300, 'OPC + GGBS': 310, 'OPC + FA': 310, 'OPC + GGBS + FA': 310, 'PPC + FA + GGBS': 570},
    45: {'PPC only': 370, 'PPC+FA': 540, 'PPC+GGBS': 540, 'OPC only': 320, 'OPC + GGBS': 330, 'OPC + FA': 330, 'OPC + GGBS + FA': 330, 'PPC + FA + GGBS': 600},
    50: {'PPC only': 340, 'PPC+FA': 350, 'PPC+GGBS': 350, 'OPC only': 330, 'OPC + GGBS': 340, 'OPC + FA': 340, 'OPC + GGBS + FA': 340, 'PPC + FA + GGBS': 340}
}

WC_RATIO_RULES = {
    10: (0.45, 0.7), 15: (0.45, 0.7), 20: (0.35, 0.55), 25: (0.35, 0.55),
    30: (0.35, 0.5), 35: (0.35, 0.5), 40: (0.25, 0.42), 45: (0.25, 0.42), 50: (0.25, 0.42)
}
MAX_WATER_RULE = 186.0

# ----------------------------
# Utility functions
# ----------------------------
def calculate_target_strength(grade: int) -> float:
    if grade <= 15: s = 3.5
    elif grade <= 25: s = 4.0
    else: s = 5.0
    return grade + 1.65 * s

def check_all_constraints(recipe: dict) -> (bool, str):
    blend = recipe['BLEND']
    if 'OPC' in blend and recipe.get('CEMENT PPC', 0) > 1e-6: return False, "Blend Fail: OPC blend cannot contain PPC"
    if 'PPC' in blend and (recipe.get('CEMENT OPC GRADE 43', 0) > 1e-6 or recipe.get('CEMENT OPC GRADE 53', 0) > 1e-6): return False, "Blend Fail: PPC blend cannot contain OPC"
    if 'PFA' not in blend and recipe.get('FLY ASH', 0) > 1e-6: return False, "Blend Fail: Non-PFA blend cannot contain Fly Ash"
    if 'GGBS' not in blend and recipe.get('GGBS', 0) > 1e-6: return False, "Blend Fail: Non-GGBS blend cannot contain GGBS"
    tcm = sum(recipe.get(col, 0) for col in CM_COLS)
    if tcm < 1e-6: return False, "TCM is zero"
    water = recipe.get('WATER', 0)
    wc_ratio = water / tcm if tcm>1e-6 else 999
    grade = recipe['GRADE']
    
    # This total_mass check now correctly uses the updated DENSITY_COLS
    total_mass = sum(recipe.get(col, 0) for col in DENSITY_COLS) 
    if not (2350 <= total_mass <= 2700): return False, f"Rule Fail: Total Mass ({total_mass:.1f}) out of range [2350, 2700]"

    fly_ash = recipe.get('FLY ASH', 0); ggbs = recipe.get('GGBS', 0)
    if (fly_ash + ggbs) / tcm > 0.50: return False, "Rule Fail: (FA+GGBS) > 50% TCM"
    if fly_ash / tcm > 0.40: return False, "Rule Fail: FA > 40% TCM"
    if ggbs / tcm > 0.50: return False, "Rule Fail: GGBS > 50% TCM"

    rule_blend_name = BLEND_MAP.get(blend)
    if not rule_blend_name: return False, f"Invalid blend name: {blend}"
    min_cm = MIN_CM_TABLE[grade][rule_blend_name]; max_cm = MAX_CM_TABLE[grade][rule_blend_name]
    if not (min_cm <= tcm <= max_cm): return False, f"Rule Fail: TCM ({tcm:.1f}) out of range [{min_cm}, {max_cm}]"

    min_wc, max_wc = WC_RATIO_RULES[grade]
    if not (min_wc <= wc_ratio <= max_wc): return False, f"Rule Fail: W/C ({wc_ratio:.2f}) out of range [{min_wc}, {max_wc}]"
    if water > MAX_WATER_RULE: return False, f"Rule Fail: Water ({water:.1f}) > Max ({MAX_WATER_RULE})"

    agg_10mm = recipe.get('10 MM - II', 0); agg_20mm = recipe.get('20 MM - II', 0)
    sand = recipe.get('SAND', 0)
    total_coarse_agg = agg_10mm + agg_20mm
    total_sand = sand
    total_agg = total_coarse_agg + total_sand
    if total_agg < 1e-6: return False, "Total Aggregates are zero"
    if total_coarse_agg < 1e-6: return False, "Total Coarse Aggregates are zero"
    if total_sand < 1e-6: return False, "Total Sand is zero"
    if agg_20mm > 1e-6:
        ratio_10_20 = agg_10mm / agg_20mm
        if not (0.5 <= ratio_10_20 <= 2.0): return False, f"Rule Fail: 10/20 Ratio ({ratio_10_20:.2f}) out of range [0.5, 2.0]"
    elif agg_10mm > 1e-6: return False, "Rule Fail: 20mm is 0 but 10mm > 0"
    sand_coarse_ratio = total_sand / total_coarse_agg if total_coarse_agg > 1e-6 else 999
    if not (0.5 <= sand_coarse_ratio <= 0.8): return False, f"Rule Fail: Sand/Coarse Agg Ratio ({sand_coarse_ratio:.2f}) out of range [0.5, 0.8]"
    return True, "Valid"

# ----------------------------
# GLOBAL STATE used by objective
# ----------------------------
GLOBAL_STATE = {}

def _objective_for_de(x_flat):
    models = GLOBAL_STATE['models']
    user_inputs = GLOBAL_STATE['user_inputs']
    constraints = GLOBAL_STATE['constraints']
    target_strength = GLOBAL_STATE['target_strength']

    max_target_strength = target_strength * 1.025

    recipe = dict(zip(INGREDIENT_COLS, x_flat))
    recipe.update(user_inputs)
    is_valid, message = check_all_constraints(recipe)
    if not is_valid:
        return 1e9

    model_28 = models['model_28_day']
    model_input_df = pd.DataFrame([recipe], columns=MODEL_INPUT_COLS)
    try:
        strength_28_day = float(model_28.predict(model_input_df)[0])
    except Exception:
        return 1e9

    if strength_28_day < (target_strength - 0.01):
        return 1e9
    if strength_28_day > max_target_strength:
        return 1e9

    total_cost = sum(recipe.get(col, 0) * cost for col, cost in INGREDIENT_COSTS.items())
    if total_cost < 1e-6:
        return 1e9
    strength_cost_ratio = strength_28_day / total_cost
    return -strength_cost_ratio

# ----------------------------
# Model training (loaded and cached)
# ----------------------------
@st.cache_resource
def load_models_and_ui(data_file_path: str = 'cleaned_dataset_no_crushed.csv'):
    try:
        df = pd.read_csv(data_file_path)
    except FileNotFoundError:
        return None
    X = df[[c for c in MODEL_INPUT_COLS if c in df.columns]]
    y_28 = df['STRENGTH AVG 28 DAYS']
    y_7 = df['STRENGTH AVG 7 DAYS']
    categorical_features = ['BLEND']
    preprocessor = ColumnTransformer(
        transformers=[('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)],
        remainder='passthrough'
    )
    model_28 = Pipeline(steps=[('preprocessor', preprocessor), ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))])
    model_28.fit(X, y_28)
    model_7 = Pipeline(steps=[('preprocessor', preprocessor), ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))])
    model_7.fit(X, y_7)

    # Build bounds defensively: if column missing, set (0,0)
    bounds = {}
    for col in INGREDIENT_COLS:
        if col in df.columns:
            bounds[col] = (float(df[col].min()), float(df[col].max()))
        else:
            bounds[col] = (0.0, 0.0)

    grades = sorted(df['GRADE'].unique())
    blends = sorted(df['BLEND'].unique())
    return {'model_28_day': model_28, 'model_7_day': model_7}, bounds, [int(g) for g in grades], blends

# ----------------------------
# Optimizer runner
# ----------------------------
def run_optimizer_parallel(user_inputs: dict, models: dict, constraints: dict, selected_opc_grade: int = None, popsize: int = 15, maxiter: int = 1000, workers: int = 1):
    default_bounds = constraints['ingredient_bounds']
    dynamic_bounds = []
    user_blend = user_inputs['BLEND']
    for col in INGREDIENT_COLS:
        default_min, default_max = default_bounds.get(col, (0.0, 0.0))
        # Hide components based on blend
        if 'PPC' in user_blend and col in ['CEMENT OPC GRADE 43', 'CEMENT OPC GRADE 53']:
            dynamic_bounds.append((0.0, 0.0)); continue
        if 'OPC' in user_blend:
            if col == 'CEMENT PPC':
                dynamic_bounds.append((0.0, 0.0)); continue
            if selected_opc_grade == 43 and col == 'CEMENT OPC GRADE 53':
                dynamic_bounds.append((0.0, 0.0)); continue
            if selected_opc_grade == 53 and col == 'CEMENT OPC GRADE 43':
                dynamic_bounds.append((0.0, 0.0)); continue
        if 'PFA' not in user_blend and col == 'FLY ASH':
            dynamic_bounds.append((0.0, 0.0)); continue
        if 'GGBS' not in user_blend and col == 'GGBS':
            dynamic_bounds.append((0.0, 0.0)); continue
        dynamic_bounds.append((default_min, default_max))

    target_strength = calculate_target_strength(user_inputs['GRADE'])

    GLOBAL_STATE['models'] = models
    GLOBAL_STATE['constraints'] = constraints
    GLOBAL_STATE['user_inputs'] = user_inputs
    GLOBAL_STATE['target_strength'] = target_strength

    pool = None
    try:
        if workers and workers > 1:
            cpu_count = multiprocessing.cpu_count()
            workers = min(workers, cpu_count)
            ctx = multiprocessing.get_context('spawn')
            pool = ctx.Pool(processes=workers, initializer=_init_worker,
                            initargs=(models, user_inputs, constraints, target_strength))
            worker_map = pool.map
        else:
            worker_map = None

        result = differential_evolution(
            func=_objective_for_de,
            bounds=dynamic_bounds,
            strategy='best1bin',
            maxiter=maxiter,
            popsize=popsize,
            tol=0.01,
            recombination=0.7,
            seed=42,
            workers=worker_map
        )
    finally:
        if pool is not None:
            pool.close()
            pool.join()
        GLOBAL_STATE.clear()

    if result.success and result.fun < 1e8:
        optimal_x = result.x
        optimal_recipe = dict(zip(INGREDIENT_COLS, optimal_x))
        optimal_recipe.update(user_inputs)
        model_28 = models['model_28_day']
        model_7 = models['model_7_day']
        model_input_df = pd.DataFrame([optimal_recipe], columns=MODEL_INPUT_COLS)
        strength_28_day = float(model_28.predict(model_input_df)[0])
        strength_7_day = float(model_7.predict(model_input_df)[0])
        tcm = sum(optimal_recipe.get(col, 0) for col in CM_COLS)
        water = optimal_recipe.get('WATER', 0)
        wc_ratio = water / tcm if tcm > 1e-6 else 0
        total_cost = sum(optimal_recipe.get(col, 0) * cost for col, cost in INGREDIENT_COSTS.items())
        strength_cost_ratio = (strength_28_day / total_cost) if total_cost > 1e-6 else 0
        
        # --- NEW: Calculate Total Density (now using corrected DENSITY_COLS) ---
        total_density = sum(optimal_recipe.get(col, 0) for col in DENSITY_COLS)
        # --- END NEW ---
        
        final_results = {
            'recipe': optimal_recipe, 'strength_28_day': strength_28_day, 'strength_7_day': strength_7_day,
            'wc_ratio': wc_ratio, 'total_cost': total_cost, 'strength_cost_ratio': strength_cost_ratio,
            'total_density': total_density  # --- NEW: Add to results
        }
        return final_results, "Optimization Successful"
    else:
        if hasattr(result, "fun") and result.fun >= 1e9:
            target_strength = calculate_target_strength(user_inputs['GRADE'])
            return None, f"Optimization Failed. Could not find any valid recipe meeting the minimum target strength ({target_strength:.2f} MPa). Rules are likely too strict."
        else:
            return None, "Optimization Failed. The process did not converge successfully. Try adjusting inputs slightly."

# ----------------------------
# Streamlit App
# ----------------------------
st.set_page_config(page_title="ceMix.ai", layout='wide')
st.title("ceMix.ai")

with st.sidebar:
    st.header("Data & Model")
    data_path = st.text_input("CSV data path:", value='cleaned_dataset_no_crushed.csv')
    st.markdown("---")
    st.header("Optimization Settings")
    popsize = st.slider("DE Popsize (affects runtime)", min_value=5, max_value=250, value=50, step=5)
    maxiter = st.number_input("Max generations (maxiter)", min_value=10, max_value=2000, value=200)
    workers = st.slider("Parallel workers (processes)", min_value=1, max_value=min(16, multiprocessing.cpu_count()), value=min(4, multiprocessing.cpu_count()))
    st.caption("Increase workers to parallelize evaluation across population. Use popsize to control population size.")

load_result = load_models_and_ui(data_path)
if load_result is None:
    st.error(f"Data file not found at: {data_path}. Upload or correct path and reload.")
    st.stop()

models, bounds, grades, blends = load_result

st.sidebar.header("Inputs")
user_blend = st.sidebar.selectbox("Select Blend:", options=blends)
user_grade = st.sidebar.selectbox("Select Grade (M):", options=grades)
user_slump = st.sidebar.number_input("Enter Specified Slump (mm):", min_value=50, max_value=200, value=125, step=25)

selected_opc_grade_input = None
if 'OPC' in user_blend:
    selected_opc_grade_input = st.sidebar.radio("Select OPC Grade to Use:", (43, 53))

if st.sidebar.button("Optimize for Best Value"):
    user_inputs = {"GRADE": user_grade, "BLEND": user_blend, "SPECIFIED SLUMP": user_slump}
    
    start_time = time.time()

    with st.spinner("Running optimizer — this may take a bit depending on popsize & workers..."):
        results, message = run_optimizer_parallel(user_inputs, models, {'ingredient_bounds': bounds}, selected_opc_grade=selected_opc_grade_input, popsize=popsize, maxiter=maxiter, workers=workers)
    
    elapsed_time = time.time() - start_time

    if results:
        st.success(message)
        recipe = results['recipe']

        target_strength = calculate_target_strength(user_grade)
        max_target_strength = target_strength * 1.025
        
        st.subheader("Optimal Recipe (kg/m³)")
        st.info(f"Required Strength Range: {target_strength:.2f} MPa (Min) to {max_target_strength:.2f} MPa (Max)")

        # --- MODIFIED: Changed to 2 rows of 3 columns for metrics ---
        col1, col2, col3 = st.columns(3) 
        col4, col5, col6 = st.columns(3)

        col1.metric("Predicted 28-Day Strength", f"{results['strength_28_day']:.2f} MPa")
        col2.metric("Total Cost / m³", f"₹{results['total_cost']:.2f}")
        col3.metric("Strength/Cost Ratio", f"{results['strength_cost_ratio']:.3f} MPa/₹")
        col4.metric("Final W/C Ratio", f"{results['wc_ratio']:.3f}")
        col5.metric("Optimization Time", f"{elapsed_time:.2f} s")
        
        # --- MODIFIED: Added Density Metric with error handling ---
        try:
            density_val = float(results['total_density'])
            col6.metric("Total Density", f"{density_val:.1f} kg/m³")
        except Exception as e:
            col6.metric("Total Density", "Error")
            st.warning(f"Could not display density. Error: {e}. Results dict: {results}")
        # --- END MODIFICATION ---
        
        st.markdown("---")
        recipe_for_display = recipe.copy()
        recipe_df = pd.DataFrame.from_dict(recipe_for_display, orient='index', columns=['Value'])
        
        # Remove GRADE, BLEND, and SPECIFIED SLUMP from the table first
        exclude_cols = ['GRADE', 'BLEND', 'SPECIFIED SLUMP']
        recipe_df = recipe_df[~recipe_df.index.isin(exclude_cols)]
        
        # Separate numeric and non-numeric columns
        numeric_values = pd.to_numeric(recipe_df['Value'], errors='coerce')
        recipe_df['Value_numeric'] = numeric_values
        
        # Filter out zero/negative numeric values
        mask = recipe_df['Value_numeric'] > 1e-6
        recipe_df = recipe_df[mask].copy()
        
        # Only include ingredients in display order
        display_order = [col for col in INGREDIENT_COLS if col in recipe_df.index]
        recipe_df = recipe_df.loc[display_order]
        
        # Format values as numbers only (no units) and create a proper table with ingredient names as a column
        recipe_df['Quantity (kg/m³)'] = recipe_df['Value_numeric'].apply(lambda x: f"{x:.2f}" if pd.notna(x) else "")
        
        # Keep only the quantity column and reset index to expose ingredient names
        recipe_df = recipe_df[['Quantity (kg/m³)']].reset_index().rename(columns={'index': 'Ingredient'})
        
        # Display with reduced column spacing using CSS
        st.markdown("""
        <style>
        .stDataFrame table {
            width: 100%;
        }
        .stDataFrame th, .stDataFrame td {
            padding: 4px 8px !important;
        }
        .stDataFrame th {
            width: auto !important;
        }
        </style>
        """, unsafe_allow_html=True)
        
        st.dataframe(
            recipe_df,
            use_container_width=True,
            hide_index=True
        )
    else:
        st.error(message)
else:
    st.info("Select inputs and click 'Optimize for Best Value'.")