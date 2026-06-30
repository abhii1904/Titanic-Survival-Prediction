# ==========================================================
# 🚢 TITANIC SURVIVAL PREDICTION — Premium Edition
# ==========================================================
# A production-ready, cinematic web application for
# predicting passenger survival on the RMS Titanic.
#
# Backend logic: UNCHANGED (model, encoding, prediction)
# Frontend: Completely redesigned with premium UI/UX
# ==========================================================
import streamlit as st
import joblib
# ==========================================================
# Page Configuration (MUST be the first Streamlit command)
# ==========================================================
st.set_page_config(
    page_title="Titanic Survival Prediction",
    page_icon="🚢",
    layout="centered",
    initial_sidebar_state="collapsed",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": "Titanic Survival Prediction — Premium Edition"
    }
)
# ==========================================================
# Load Trained Model
# ==========================================================
model = joblib.load("models/titanic_model.pkl")
# ==========================================================
# Session State Initialization
# ==========================================================
if "intro_played" not in st.session_state:
    st.session_state.intro_played = False
if "prediction_made" not in st.session_state:
    st.session_state.prediction_made = False
if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None
# ==========================================================
# ██████  CUSTOM CSS — MASTER STYLESHEET
# ==========================================================
def inject_custom_css():
    """Inject the complete custom CSS overriding all Streamlit defaults."""
    st.markdown("""
    <style>
    /* ==========================================================
       GOOGLE FONTS
       ========================================================== */
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800;900&family=Inter:wght@300;400;500;600;700&display=swap');
    /* ==========================================================
       CSS CUSTOM PROPERTIES — DESIGN TOKENS
       ========================================================== */
    :root {
        --primary:        #0B1F3A;
        --primary-deep:   #061325;
        --secondary:      #163A5F;
        --accent:         #5DADE2;
        --accent-glow:    rgba(93, 173, 226, 0.35);
        --glass-white:    rgba(255, 255, 255, 0.06);
        --glass-border:   rgba(255, 255, 255, 0.10);
        --glass-hover:    rgba(255, 255, 255, 0.10);
        --highlight:      #F5F5F5;
        --text-secondary: rgba(245, 245, 245, 0.55);
        --success:        #2ECC71;
        --success-glow:   rgba(46, 204, 113, 0.25);
        --danger:         #E74C3C;
        --danger-glow:    rgba(231, 76, 60, 0.20);
        --radius:         14px;
        --radius-lg:      24px;
        --transition:     all 0.35s cubic-bezier(0.4, 0, 0.2, 1);
        --font-heading:   'Poppins', sans-serif;
        --font-body:      'Inter', sans-serif;
    }
    /* ==========================================================
       HIDE STREAMLIT DEFAULT CHROME
       ========================================================== */
    #MainMenu,
    footer,
    header,
    [data-testid="stDecoration"],
    [data-testid="stToolbar"],
    [data-testid="stStatusWidget"] {
        display: none !important;
    }
    /* ==========================================================
       GLOBAL TYPOGRAPHY
       ========================================================== */
    html, body, [class*="css"], [class*="st-"],
    .stMarkdown, .stSelectbox, .stNumberInput {
        font-family: var(--font-body) !important;
    }
    h1, h2, h3, h4, h5, h6 {
        font-family: var(--font-heading) !important;
    }
    /* ==========================================================
       APP BACKGROUND — ANIMATED DEEP OCEAN GRADIENT
       ========================================================== */
    .stApp {
        background: linear-gradient(
            160deg,
            #040d1a 0%,
            #0B1F3A 25%,
            #0d2847 50%,
            #0B1F3A 75%,
            #061325 100%
        );
        background-size: 400% 400%;
        animation: oceanGradient 20s ease infinite;
        min-height: 100vh;
    }
    @keyframes oceanGradient {
        0%   { background-position: 0% 50%; }
        50%  { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    /* ==========================================================
       MAIN CONTAINER — CENTERED LAYOUT
       ========================================================== */
    .main .block-container {
        max-width: 720px !important;
        padding: 2rem 1.5rem 4rem 1.5rem !important;
        margin: 0 auto;
    }
    /* Reduce top padding since we hid the header */
    .stApp > .main {
        padding-top: 0;
    }
    /* ==========================================================
       WIDGET OVERRIDES — SELECTBOX
       ========================================================== */
    /* Selectbox outer container */
    .stSelectbox > div > div {
        background: var(--glass-white) !important;
        border: 1px solid var(--glass-border) !important;
        border-radius: var(--radius) !important;
        transition: var(--transition);
    }
    .stSelectbox > div > div:hover {
        background: var(--glass-hover) !important;
        border-color: rgba(93, 173, 226, 0.25) !important;
    }
    .stSelectbox > div > div:focus-within {
        border-color: var(--accent) !important;
        box-shadow: 0 0 0 3px var(--accent-glow) !important;
    }
    /* Selectbox dropdown arrow */
    .stSelectbox svg {
        fill: var(--accent) !important;
    }
    /* Selectbox label */
    .stSelectbox > label {
        display: none !important;
    }
    /* Dropdown menu styling */
    [data-baseweb="popover"] {
        background: rgba(11, 31, 58, 0.96) !important;
        border: 1px solid var(--glass-border) !important;
        border-radius: var(--radius) !important;
        backdrop-filter: blur(20px) !important;
        -webkit-backdrop-filter: blur(20px) !important;
    }
    [data-baseweb="popover"] li {
        color: var(--highlight) !important;
        border-radius: 8px !important;
        transition: var(--transition);
    }
    [data-baseweb="popover"] li:hover {
        background: rgba(93, 173, 226, 0.15) !important;
    }
    [role="option"][aria-selected="true"] {
        background: rgba(93, 173, 226, 0.20) !important;
    }
    /* ==========================================================
       WIDGET OVERRIDES — NUMBER INPUT
       ========================================================== */
    .stNumberInput > div > div > input {
        background: var(--glass-white) !important;
        border: 1px solid var(--glass-border) !important;
        border-radius: var(--radius) !important;
        color: var(--highlight) !important;
        font-family: var(--font-body) !important;
        font-size: 0.95rem !important;
        padding: 0.7rem 1rem !important;
        transition: var(--transition);
    }
    .stNumberInput > div > div > input:hover {
        background: var(--glass-hover) !important;
        border-color: rgba(93, 173, 226, 0.25) !important;
    }
    .stNumberInput > div > div > input:focus {
        border-color: var(--accent) !important;
        box-shadow: 0 0 0 3px var(--accent-glow) !important;
        outline: none !important;
    }
    .stNumberInput > label {
        display: none !important;
    }
    /* Number input +/- buttons */
    .stNumberInput button {
        background: var(--glass-white) !important;
        border: 1px solid var(--glass-border) !important;
        color: var(--accent) !important;
        transition: var(--transition);
    }
    .stNumberInput button:hover {
        background: rgba(93, 173, 226, 0.15) !important;
        border-color: var(--accent) !important;
    }
    /* ==========================================================
       WIDGET OVERRIDES — PREDICT BUTTON
       ========================================================== */
    .st-key-predict_btn > div > button {
        width: 100%;
        padding: 1.1rem 2.5rem !important;
        background: linear-gradient(135deg, #163A5F 0%, #1a5276 40%, #5DADE2 100%) !important;
        color: #ffffff !important;
        font-family: var(--font-heading) !important;
        font-size: 1.1rem !important;
        font-weight: 700 !important;
        letter-spacing: 3px !important;
        text-transform: uppercase !important;
        border: none !important;
        border-radius: 50px !important;
        cursor: pointer !important;
        position: relative;
        overflow: hidden;
        transition: var(--transition);
        box-shadow:
            0 4px 20px rgba(93, 173, 226, 0.3),
            0 0 40px rgba(93, 173, 226, 0.08);
        animation: buttonPulse 3s ease-in-out infinite;
    }
    .st-key-predict_btn > div > button:hover {
        transform: translateY(-3px) !important;
        box-shadow:
            0 8px 35px rgba(93, 173, 226, 0.45),
            0 0 60px rgba(93, 173, 226, 0.15) !important;
        filter: brightness(1.1);
    }
    .st-key-predict_btn > div > button:active {
        transform: translateY(-1px) scale(0.985) !important;
    }
    @keyframes buttonPulse {
        0%, 100% {
            box-shadow:
                0 4px 20px rgba(93, 173, 226, 0.3),
                0 0 40px rgba(93, 173, 226, 0.08);
        }
        50% {
            box-shadow:
                0 4px 30px rgba(93, 173, 226, 0.45),
                0 0 60px rgba(93, 173, 226, 0.18);
        }
    }
    /* ==========================================================
       FORM SECTION STYLING — GLASSMORPHISM CONTAINERS
       ========================================================== */
    .st-key-form_section {
        background: rgba(255, 255, 255, 0.035);
        backdrop-filter: blur(24px);
        -webkit-backdrop-filter: blur(24px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: var(--radius-lg);
        padding: 2rem 2rem 1.5rem 2rem;
        margin-bottom: 1.5rem;
        box-shadow:
            0 8px 32px rgba(0, 0, 0, 0.25),
            inset 0 1px 0 rgba(255, 255, 255, 0.06);
        animation: fadeInUp 0.8s ease-out both;
    }
    .st-key-result_section {
        animation: fadeInUp 0.6s ease-out both;
    }
    .st-key-button_section {
        animation: fadeInUp 0.9s ease-out both;
        animation-delay: 0.15s;
    }
    /* ==========================================================
       CUSTOM LABEL STYLES
       ========================================================== */
    .input-label {
        display: flex;
        align-items: center;
        gap: 10px;
        font-family: var(--font-heading);
        font-size: 0.82rem;
        font-weight: 600;
        color: rgba(245, 245, 245, 0.75);
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-bottom: 8px;
        padding-left: 4px;
    }
    .input-label .label-icon {
        font-size: 1.05rem;
        opacity: 0.8;
    }
    /* ==========================================================
       HEADER STYLES
       ========================================================== */
    .titanic-header {
        text-align: center;
        padding: 3rem 1rem 2rem 1rem;
        position: relative;
        animation: fadeInUp 0.7s ease-out both;
    }
    .header-anchor {
        font-size: 2.8rem;
        display: inline-block;
        animation: anchorFloat 4s ease-in-out infinite;
        filter: drop-shadow(0 0 12px rgba(93, 173, 226, 0.4));
        margin-bottom: 0.5rem;
    }
    .header-title {
        font-family: var(--font-heading) !important;
        font-size: 3.2rem !important;
        font-weight: 900 !important;
        letter-spacing: 10px !important;
        background: linear-gradient(135deg, #F5F5F5 0%, #5DADE2 50%, #AED6F1 100%);
        background-size: 200% auto;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        animation: gradientText 4s linear infinite;
        margin: 0 !important;
        padding: 0 !important;
        line-height: 1.2 !important;
        text-shadow: none !important;
    }
    .header-tagline {
        font-family: var(--font-heading);
        font-size: 1.05rem;
        font-weight: 300;
        color: var(--accent);
        letter-spacing: 5px;
        text-transform: uppercase;
        margin-top: 0.4rem;
        opacity: 0.8;
    }
    .header-desc {
        font-family: var(--font-body);
        font-size: 0.92rem;
        color: var(--text-secondary);
        max-width: 480px;
        margin: 1.2rem auto 0 auto;
        line-height: 1.7;
    }
    /* Wave divider SVG */
    .wave-divider {
        width: 180px;
        height: 20px;
        margin: 1.2rem auto;
        opacity: 0.3;
    }
    .wave-divider path {
        fill: none;
        stroke: var(--accent);
        stroke-width: 2;
    }
    @keyframes anchorFloat {
        0%, 100% { transform: translateY(0) rotate(0deg); }
        25%      { transform: translateY(-8px) rotate(3deg); }
        75%      { transform: translateY(4px) rotate(-2deg); }
    }
    @keyframes gradientText {
        0%   { background-position: 0% center; }
        100% { background-position: 200% center; }
    }
    /* ==========================================================
       SECTION HEADERS INSIDE FORM
       ========================================================== */
    .section-header {
        display: flex;
        align-items: center;
        gap: 12px;
        font-family: var(--font-heading);
        font-size: 1.05rem;
        font-weight: 700;
        color: var(--highlight);
        margin-bottom: 1.5rem;
        padding-bottom: 0.8rem;
        border-bottom: 1px solid rgba(93, 173, 226, 0.15);
        letter-spacing: 0.5px;
    }
    .section-header .sec-icon {
        font-size: 1.3rem;
        filter: drop-shadow(0 0 6px rgba(93, 173, 226, 0.3));
    }
    /* ==========================================================
       RESULT CARDS
       ========================================================== */
    .result-card {
        border-radius: var(--radius-lg);
        padding: 2rem 2rem;
        margin-top: 1rem;
        position: relative;
        overflow: hidden;
        animation: resultAppear 0.7s cubic-bezier(0.34, 1.56, 0.64, 1) both;
    }
    .result-card::before {
        content: '';
        position: absolute;
        top: 0; left: 0;
        width: 100%; height: 100%;
        opacity: 0.07;
        pointer-events: none;
    }
    .result-card .result-icon {
        font-size: 3rem;
        margin-bottom: 0.5rem;
    }
    .result-card .result-title {
        font-family: var(--font-heading);
        font-size: 1.55rem;
        font-weight: 800;
        letter-spacing: 1px;
        margin-bottom: 0.5rem;
    }
    .result-card .result-message {
        font-family: var(--font-body);
        font-size: 0.95rem;
        line-height: 1.7;
        opacity: 0.8;
    }
    .result-card .result-decoration {
        position: absolute;
        right: -20px;
        bottom: -20px;
        font-size: 8rem;
        opacity: 0.04;
        pointer-events: none;
    }
    /* === SURVIVED === */
    .result-survived {
        background: linear-gradient(135deg,
            rgba(46, 204, 113, 0.08) 0%,
            rgba(39, 174, 96, 0.04) 100%);
        border: 1px solid rgba(46, 204, 113, 0.2);
        box-shadow:
            0 0 30px rgba(46, 204, 113, 0.08),
            0 8px 32px rgba(0, 0, 0, 0.2);
    }
    .result-survived .result-title {
        color: #2ECC71;
    }
    .result-survived .result-glow {
        position: absolute;
        top: -50%; left: -50%;
        width: 200%; height: 200%;
        background: radial-gradient(circle, rgba(46, 204, 113, 0.08) 0%, transparent 70%);
        animation: glowPulse 3s ease-in-out infinite;
        pointer-events: none;
    }
    /* === NOT SURVIVED === */
    .result-not-survived {
        background: linear-gradient(135deg,
            rgba(192, 57, 43, 0.07) 0%,
            rgba(231, 76, 60, 0.03) 100%);
        border: 1px solid rgba(231, 76, 60, 0.18);
        box-shadow:
            0 0 30px rgba(231, 76, 60, 0.06),
            0 8px 32px rgba(0, 0, 0, 0.2);
    }
    .result-not-survived .result-title {
        color: #E67E73;
    }
    .result-not-survived .result-glow {
        position: absolute;
        top: -50%; left: -50%;
        width: 200%; height: 200%;
        background: radial-gradient(circle, rgba(231, 76, 60, 0.06) 0%, transparent 70%);
        animation: glowPulse 4s ease-in-out infinite;
        pointer-events: none;
    }
    /* Celebration particles for survived */
    .celebration {
        position: absolute;
        top: 0; left: 0;
        width: 100%; height: 100%;
        pointer-events: none;
        overflow: hidden;
    }
    .celebration .c-particle {
        position: absolute;
        width: 5px; height: 5px;
        border-radius: 50%;
        animation: celebrationRise 2.5s ease-out forwards;
        opacity: 0;
    }
    @keyframes celebrationRise {
        0%   { transform: translateY(100px) scale(0); opacity: 0; }
        20%  { opacity: 1; }
        100% { transform: translateY(-150px) scale(1); opacity: 0; }
    }
    @keyframes resultAppear {
        0% {
            opacity: 0;
            transform: translateY(25px) scale(0.96);
        }
        100% {
            opacity: 1;
            transform: translateY(0) scale(1);
        }
    }
    @keyframes glowPulse {
        0%, 100% { opacity: 0.5; transform: scale(1); }
        50%      { opacity: 1; transform: scale(1.05); }
    }
    /* ==========================================================
       BACKGROUND OCEAN ELEMENTS
       ========================================================== */
    /* --- Floating particles --- */
    .bg-particles {
        position: fixed;
        top: 0; left: 0;
        width: 100%; height: 100%;
        pointer-events: none;
        z-index: 0;
        overflow: hidden;
    }
    .bg-particles .bp {
        position: absolute;
        border-radius: 50%;
        background: rgba(93, 173, 226, 0.25);
        animation: particleDrift linear infinite;
    }
    @keyframes particleDrift {
        0%   { transform: translateY(100vh) rotate(0deg); opacity: 0; }
        10%  { opacity: 1; }
        90%  { opacity: 1; }
        100% { transform: translateY(-10vh) rotate(360deg); opacity: 0; }
    }
    /* --- Ocean waves at bottom --- */
    .ocean-waves {
        position: fixed;
        bottom: -5px;
        left: 0;
        width: 100%;
        height: 90px;
        pointer-events: none;
        z-index: 0;
        overflow: hidden;
    }
    .ocean-waves svg {
        position: absolute;
        bottom: 0;
        left: 0;
        width: 200%;
        height: 100%;
    }
    .ocean-waves .wave-1 {
        animation: waveSlide 14s linear infinite;
        opacity: 0.06;
    }
    .ocean-waves .wave-2 {
        animation: waveSlide 10s linear infinite reverse;
        opacity: 0.04;
    }
    .ocean-waves .wave-3 {
        animation: waveSlide 18s linear infinite;
        opacity: 0.025;
    }
    @keyframes waveSlide {
        0%   { transform: translateX(0); }
        100% { transform: translateX(-50%); }
    }
    /* --- Moonlight glow --- */
    .moonlight {
        position: fixed;
        top: -100px;
        right: -100px;
        width: 500px;
        height: 500px;
        border-radius: 50%;
        background: radial-gradient(circle,
            rgba(93, 173, 226, 0.06) 0%,
            rgba(93, 173, 226, 0.02) 40%,
            transparent 70%);
        pointer-events: none;
        z-index: 0;
        animation: moonGlow 8s ease-in-out infinite alternate;
    }
    @keyframes moonGlow {
        0%   { opacity: 0.6; transform: scale(1); }
        100% { opacity: 1; transform: scale(1.1); }
    }
    /* --- Anchor watermark --- */
    .anchor-watermark {
        position: fixed;
        bottom: 10%;
        right: 5%;
        font-size: 18rem;
        opacity: 0.015;
        pointer-events: none;
        z-index: 0;
        animation: anchorFloat 12s ease-in-out infinite;
        color: var(--accent);
    }
    /* ==========================================================
       CINEMATIC INTRO OVERLAY
       ========================================================== */
    .intro-overlay {
        position: fixed;
        top: 0; left: 0;
        width: 100vw; height: 100vh;
        background: #030a14;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        z-index: 999999;
        animation: introFadeOut 1.5s ease-in-out forwards;
        animation-delay: 4.5s;
        overflow: hidden;
    }
    .intro-overlay * {
        z-index: 2;
    }
    /* Intro fog layers */
    .intro-fog {
        position: absolute;
        top: 0; left: -50%;
        width: 200%; height: 100%;
        z-index: 1;
        pointer-events: none;
    }
    .intro-fog-1 {
        background: radial-gradient(ellipse at 30% 60%,
            rgba(93, 173, 226, 0.04) 0%, transparent 60%);
        animation: fogDrift 8s ease-in-out infinite alternate;
    }
    .intro-fog-2 {
        background: radial-gradient(ellipse at 70% 40%,
            rgba(93, 173, 226, 0.03) 0%, transparent 55%);
        animation: fogDrift 12s ease-in-out infinite alternate-reverse;
    }
    @keyframes fogDrift {
        0%   { transform: translateX(-5%) translateY(0); }
        100% { transform: translateX(5%) translateY(-10px); }
    }
    /* Intro particles */
    .intro-particle {
        position: absolute;
        border-radius: 50%;
        background: rgba(93, 173, 226, 0.4);
        pointer-events: none;
    }
    /* Intro ocean wave at bottom */
    .intro-ocean {
        position: absolute;
        bottom: 0; left: 0;
        width: 200%;
        height: 120px;
        z-index: 1;
    }
    .intro-ocean svg {
        width: 100%; height: 100%;
        animation: waveSlide 10s linear infinite;
    }
    /* Intro ship silhouette */
    .intro-ship {
        position: absolute;
        bottom: 80px;
        width: 55%;
        max-width: 600px;
        opacity: 0;
        transform: translateX(80px);
        animation: shipEmerge 2.5s ease-out forwards;
        animation-delay: 0.8s;
        z-index: 3;
        filter: drop-shadow(0 0 30px rgba(93, 173, 226, 0.15));
    }
    @keyframes shipEmerge {
        0%   { opacity: 0; transform: translateX(80px); }
        100% { opacity: 1; transform: translateX(0); }
    }
    /* Intro title */
    .intro-title {
        font-family: var(--font-heading);
        font-size: 4.5rem;
        font-weight: 900;
        letter-spacing: 16px;
        color: transparent;
        background: linear-gradient(135deg, #F5F5F5, #5DADE2, #AED6F1);
        -webkit-background-clip: text;
        background-clip: text;
        opacity: 0;
        transform: translateY(20px);
        animation: introTitleIn 1.2s ease-out forwards;
        animation-delay: 1.2s;
        text-shadow: none;
        position: relative;
        z-index: 5;
    }
    .intro-subtitle {
        font-family: var(--font-heading);
        font-size: 1.1rem;
        font-weight: 300;
        color: rgba(93, 173, 226, 0.7);
        letter-spacing: 8px;
        text-transform: uppercase;
        opacity: 0;
        transform: translateY(15px);
        animation: introTitleIn 1s ease-out forwards;
        animation-delay: 2s;
        position: relative;
        z-index: 5;
    }
    @keyframes introTitleIn {
        0%   { opacity: 0; transform: translateY(20px); }
        100% { opacity: 1; transform: translateY(0); }
    }
    @keyframes introFadeOut {
        0%   { opacity: 1; visibility: visible; }
        100% { opacity: 0; visibility: hidden; pointer-events: none; }
    }
    /* ==========================================================
       GENERAL ANIMATION KEYFRAMES
       ========================================================== */
    @keyframes fadeInUp {
        0%   { opacity: 0; transform: translateY(20px); }
        100% { opacity: 1; transform: translateY(0); }
    }
    @keyframes fadeIn {
        0%   { opacity: 0; }
        100% { opacity: 1; }
    }
    /* ==========================================================
       FORM ROW SPACING
       ========================================================== */
    .input-row {
        margin-bottom: 0.3rem;
    }
    /* ==========================================================
       DECORATIVE COMPASS ELEMENT
       ========================================================== */
    .compass-deco {
        position: fixed;
        top: 20%;
        left: -60px;
        opacity: 0.02;
        pointer-events: none;
        z-index: 0;
        animation: compassSpin 60s linear infinite;
    }
    @keyframes compassSpin {
        0%   { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }
    /* ==========================================================
       FOOTER
       ========================================================== */
    .app-footer {
        text-align: center;
        font-family: var(--font-body);
        font-size: 0.75rem;
        color: rgba(245, 245, 245, 0.2);
        margin-top: 3rem;
        padding: 1rem 0;
        border-top: 1px solid rgba(255, 255, 255, 0.04);
        letter-spacing: 1px;
    }
    .app-footer span {
        color: rgba(93, 173, 226, 0.4);
    }
    /* ==========================================================
       RESPONSIVE DESIGN
       ========================================================== */
    @media (max-width: 768px) {
        .main .block-container {
            padding: 1rem 0.8rem 3rem 0.8rem !important;
        }
        .header-title {
            font-size: 2.2rem !important;
            letter-spacing: 6px !important;
        }
        .header-tagline {
            font-size: 0.8rem;
            letter-spacing: 3px;
        }
        .intro-title {
            font-size: 2.8rem;
            letter-spacing: 10px;
        }
        .intro-subtitle {
            font-size: 0.85rem;
            letter-spacing: 5px;
        }
        .intro-ship {
            width: 80%;
            bottom: 60px;
        }
        .st-key-form_section {
            padding: 1.2rem 1rem 1rem 1rem;
        }
        .anchor-watermark {
            font-size: 10rem;
        }
    }
    @media (max-width: 480px) {
        .main .block-container {
            padding: 0.5rem 0.5rem 2rem 0.5rem !important;
        }
        .header-title {
            font-size: 1.8rem !important;
            letter-spacing: 4px !important;
        }
        .header-anchor {
            font-size: 2rem;
        }
        .intro-title {
            font-size: 2rem;
            letter-spacing: 6px;
        }
        .anchor-watermark {
            display: none;
        }
        .compass-deco {
            display: none;
        }
    }
    </style>
    """, unsafe_allow_html=True)
# ==========================================================
# ██████  CINEMATIC OPENING ANIMATION
# ==========================================================
def show_cinematic_intro():
    """Render the full-screen cinematic intro overlay.
    Uses pure CSS animations — no JavaScript required.
    The overlay auto-fades after ~5 seconds via CSS animation-delay."""
    # Generate particles with manually varied positions
    particles_html = ""
    particle_configs = [
        (10, 20, 3, 6, 0),    (25, 70, 2, 8, 1.2),
        (40, 30, 4, 5, 0.5),  (55, 80, 2, 9, 2.0),
        (70, 15, 3, 7, 0.8),  (85, 55, 2, 6, 1.5),
        (15, 90, 3, 8, 2.5),  (30, 45, 2, 7, 0.3),
        (60, 65, 4, 5, 1.8),  (80, 35, 2, 9, 1.0),
        (5, 50, 3, 6, 2.2),   (45, 10, 2, 8, 0.7),
        (65, 85, 3, 7, 1.6),  (90, 40, 2, 5, 2.8),
        (35, 60, 4, 6, 0.2),  (50, 25, 2, 8, 1.4),
        (75, 75, 3, 7, 0.6),  (20, 40, 2, 9, 2.3),
        (95, 60, 3, 5, 1.1),  (8, 75, 2, 8, 1.9),
    ]
    for (x, y, size, dur, delay) in particle_configs:
        particles_html += (
            f'<div class="intro-particle" style="'
            f'left:{x}%;top:{y}%;width:{size}px;height:{size}px;'
            f'animation:particleDrift {dur}s linear {delay}s infinite;'
            f'"></div>'
        )
    st.markdown(f"""
    <div class="intro-overlay">
        <!-- Fog layers -->
        <div class="intro-fog intro-fog-1"></div>
        <div class="intro-fog intro-fog-2"></div>
        <!-- Floating particles -->
        {particles_html}
        <!-- Titanic silhouette SVG -->
        <svg class="intro-ship" viewBox="0 0 1000 350" fill="none" xmlns="http://www.w3.org/2000/svg">
            <!-- Hull -->
            <path d="M80,280 L120,310 L880,310 L920,280 L870,220 L130,220 Z"
                  fill="rgba(93,173,226,0.10)" stroke="rgba(93,173,226,0.25)" stroke-width="1.5"/>
            <!-- Bow -->
            <path d="M130,220 L80,280 L120,310 L130,280 Z"
                  fill="rgba(93,173,226,0.08)"/>
            <!-- Superstructure -->
            <rect x="180" y="185" width="600" height="35" rx="4"
                  fill="rgba(93,173,226,0.07)" stroke="rgba(93,173,226,0.12)" stroke-width="0.8"/>
            <!-- Upper deck -->
            <rect x="220" y="158" width="520" height="27" rx="3"
                  fill="rgba(93,173,226,0.05)" stroke="rgba(93,173,226,0.10)" stroke-width="0.6"/>
            <!-- Bridge -->
            <rect x="350" y="140" width="100" height="18" rx="3"
                  fill="rgba(93,173,226,0.06)" stroke="rgba(93,173,226,0.10)" stroke-width="0.5"/>
            <!-- Smokestacks -->
            <rect x="310" y="80" width="28" height="60" rx="4"
                  fill="rgba(93,173,226,0.09)" stroke="rgba(93,173,226,0.18)" stroke-width="1"/>
            <rect x="410" y="70" width="28" height="70" rx="4"
                  fill="rgba(93,173,226,0.09)" stroke="rgba(93,173,226,0.18)" stroke-width="1"/>
            <rect x="510" y="70" width="28" height="70" rx="4"
                  fill="rgba(93,173,226,0.09)" stroke="rgba(93,173,226,0.18)" stroke-width="1"/>
            <rect x="610" y="80" width="28" height="60" rx="4"
                  fill="rgba(93,173,226,0.09)" stroke="rgba(93,173,226,0.18)" stroke-width="1"/>
            <!-- Smokestack tops / smoke wisps -->
            <ellipse cx="324" cy="78" rx="16" ry="4"
                     fill="rgba(93,173,226,0.06)"/>
            <ellipse cx="424" cy="68" rx="16" ry="4"
                     fill="rgba(93,173,226,0.06)"/>
            <ellipse cx="524" cy="68" rx="16" ry="4"
                     fill="rgba(93,173,226,0.06)"/>
            <ellipse cx="624" cy="78" rx="16" ry="4"
                     fill="rgba(93,173,226,0.06)"/>
            <!-- Masts -->
            <line x1="160" y1="100" x2="160" y2="220"
                  stroke="rgba(93,173,226,0.15)" stroke-width="2"/>
            <line x1="810" y1="110" x2="810" y2="220"
                  stroke="rgba(93,173,226,0.15)" stroke-width="2"/>
            <!-- Rigging lines -->
            <line x1="160" y1="100" x2="300" y2="158"
                  stroke="rgba(93,173,226,0.06)" stroke-width="0.8"/>
            <line x1="160" y1="100" x2="80" y2="260"
                  stroke="rgba(93,173,226,0.06)" stroke-width="0.8"/>
            <line x1="810" y1="110" x2="700" y2="158"
                  stroke="rgba(93,173,226,0.06)" stroke-width="0.8"/>
            <line x1="810" y1="110" x2="870" y2="220"
                  stroke="rgba(93,173,226,0.06)" stroke-width="0.8"/>
            <!-- Portholes -->
            <circle cx="250" cy="240" r="3" fill="rgba(93,173,226,0.15)"/>
            <circle cx="300" cy="240" r="3" fill="rgba(93,173,226,0.15)"/>
            <circle cx="350" cy="240" r="3" fill="rgba(93,173,226,0.15)"/>
            <circle cx="400" cy="240" r="3" fill="rgba(93,173,226,0.15)"/>
            <circle cx="450" cy="240" r="3" fill="rgba(93,173,226,0.15)"/>
            <circle cx="500" cy="240" r="3" fill="rgba(93,173,226,0.15)"/>
            <circle cx="550" cy="240" r="3" fill="rgba(93,173,226,0.15)"/>
            <circle cx="600" cy="240" r="3" fill="rgba(93,173,226,0.15)"/>
            <circle cx="650" cy="240" r="3" fill="rgba(93,173,226,0.15)"/>
            <circle cx="700" cy="240" r="3" fill="rgba(93,173,226,0.15)"/>
            <circle cx="750" cy="240" r="3" fill="rgba(93,173,226,0.15)"/>
            <!-- Water line reflection -->
            <path d="M90,310 Q250,320 500,312 Q750,305 910,315"
                  stroke="rgba(93,173,226,0.08)" stroke-width="1" fill="none"/>
        </svg>
        <!-- Intro ocean wave -->
        <div class="intro-ocean">
            <svg viewBox="0 0 2880 120" preserveAspectRatio="none">
                <path d="M0,60 C480,120 960,0 1440,60 C1920,120 2400,0 2880,60 L2880,120 L0,120 Z"
                      fill="rgba(93,173,226,0.06)"/>
                <path d="M0,80 C360,40 720,100 1080,70 C1440,40 1800,100 2160,70 C2520,40 2880,80 2880,80 L2880,120 L0,120 Z"
                      fill="rgba(93,173,226,0.04)"/>
            </svg>
        </div>
        <!-- Title text -->
        <div class="intro-title">TITANIC</div>
        <div class="intro-subtitle">Survival Prediction</div>
    </div>
    """, unsafe_allow_html=True)
# ==========================================================
# ██████  BACKGROUND OCEAN ELEMENTS
# ==========================================================
def show_ocean_background():
    """Render the persistent animated ocean background.
    Includes floating particles, ocean waves, moonlight glow,
    compass decoration, and anchor watermark."""
    # Generate background particles
    bg_particles = ""
    bg_configs = [
        (5, 15, 2, 18, 0),     (12, 45, 3, 22, 3),
        (20, 70, 2, 16, 7),    (28, 30, 3, 20, 1),
        (35, 85, 2, 24, 5),    (42, 55, 3, 17, 9),
        (50, 20, 2, 21, 2),    (58, 75, 3, 19, 6),
        (65, 40, 2, 23, 4),    (72, 90, 3, 15, 8),
        (80, 25, 2, 20, 10),   (88, 60, 3, 18, 3),
        (95, 35, 2, 22, 7),    (8, 80, 3, 16, 11),
        (38, 10, 2, 24, 1),    (52, 50, 3, 19, 5),
        (68, 95, 2, 21, 9),    (82, 15, 3, 17, 2),
    ]
    for (x, y, size, dur, delay) in bg_configs:
        bg_particles += (
            f'<div class="bp" style="'
            f'left:{x}%;top:{y}%;width:{size}px;height:{size}px;'
            f'animation-duration:{dur}s;animation-delay:{delay}s;'
            f'"></div>'
        )
    st.markdown(f"""
    <!-- Moonlight glow -->
    <div class="moonlight"></div>
    <!-- Anchor watermark -->
    <div class="anchor-watermark">⚓</div>
    <!-- Compass decoration -->
    <div class="compass-deco">
        <svg width="200" height="200" viewBox="0 0 200 200" fill="none">
            <circle cx="100" cy="100" r="90" stroke="rgba(93,173,226,0.5)" stroke-width="1"/>
            <circle cx="100" cy="100" r="70" stroke="rgba(93,173,226,0.3)" stroke-width="0.5"/>
            <line x1="100" y1="5" x2="100" y2="195" stroke="rgba(93,173,226,0.4)" stroke-width="0.8"/>
            <line x1="5" y1="100" x2="195" y2="100" stroke="rgba(93,173,226,0.4)" stroke-width="0.8"/>
            <line x1="30" y1="30" x2="170" y2="170" stroke="rgba(93,173,226,0.2)" stroke-width="0.5"/>
            <line x1="170" y1="30" x2="30" y2="170" stroke="rgba(93,173,226,0.2)" stroke-width="0.5"/>
            <polygon points="100,15 105,40 100,35 95,40" fill="rgba(93,173,226,0.5)"/>
        </svg>
    </div>
    <!-- Floating particles -->
    <div class="bg-particles">
        {bg_particles}
    </div>
    <!-- Ocean waves -->
    <div class="ocean-waves">
        <svg class="wave-1" viewBox="0 0 2880 100" preserveAspectRatio="none">
            <path d="M0,50 C480,100 960,0 1440,50 C1920,100 2400,0 2880,50 L2880,100 L0,100 Z"
                  fill="rgba(93,173,226,1)"/>
        </svg>
        <svg class="wave-2" viewBox="0 0 2880 100" preserveAspectRatio="none">
            <path d="M0,30 C360,80 720,10 1080,50 C1440,90 1800,20 2160,60 C2520,80 2880,40 2880,40 L2880,100 L0,100 Z"
                  fill="rgba(93,173,226,1)"/>
        </svg>
        <svg class="wave-3" viewBox="0 0 2880 100" preserveAspectRatio="none">
            <path d="M0,70 C600,20 1200,80 1800,40 C2100,20 2400,60 2880,30 L2880,100 L0,100 Z"
                  fill="rgba(93,173,226,1)"/>
        </svg>
    </div>
    """, unsafe_allow_html=True)
# ==========================================================
# ██████  HEADER SECTION
# ==========================================================
def show_header():
    """Render the premium Titanic-themed header with
    animated anchor, gradient title, and wave divider."""
    st.markdown("""
    <div class="titanic-header">
        <div class="header-anchor">⚓</div>
        <div class="header-title">TITANIC</div>
        <div class="header-tagline">Survival Prediction</div>
        <!-- Wave divider -->
        <svg class="wave-divider" viewBox="0 0 200 20">
            <path d="M0,10 Q25,0 50,10 Q75,20 100,10 Q125,0 150,10 Q175,20 200,10"
                  stroke-linecap="round"/>
        </svg>
        <div class="header-desc">
            Step aboard and discover whether a passenger would have survived
            the fateful maiden voyage of the RMS Titanic — April 15, 1912.
        </div>
    </div>
    """, unsafe_allow_html=True)
# ==========================================================
# ██████  RESULT DISPLAY FUNCTIONS
# ==========================================================
def show_survived_result():
    """Render the premium survival result card with
    green glow, celebration particles, and lifeboat icon."""
    # Generate celebration particles
    colors = ["#2ECC71", "#27AE60", "#58D68D", "#82E0AA", "#5DADE2", "#AED6F1"]
    particles = ""
    for i in range(18):
        x = 5 + (i * 5.3) % 90
        delay = (i * 0.15) % 2
        color = colors[i % len(colors)]
        size = 4 + (i % 3) * 2
        particles += (
            f'<div class="c-particle" style="'
            f'left:{x}%;bottom:20%;width:{size}px;height:{size}px;'
            f'background:{color};'
            f'animation-delay:{delay}s;'
            f'"></div>'
        )
    st.markdown(f"""
    <div class="result-card result-survived">
        <div class="result-glow"></div>
        <div class="celebration">{particles}</div>
        <div class="result-icon">🛟</div>
        <div class="result-title">Survived</div>
        <div class="result-message">
            The passenger would likely have <strong>survived</strong> the voyage.
            <br/>
            <span style="opacity:0.5;font-size:0.85rem;">
                Based on the provided passenger details and historical data analysis.
            </span>
        </div>
        <div class="result-decoration">🚢</div>
    </div>
    """, unsafe_allow_html=True)
def show_not_survived_result():
    """Render the not-survived result card with
    soft red glow, anchor icon, and respectful messaging."""
    st.markdown("""
    <div class="result-card result-not-survived">
        <div class="result-glow"></div>
        <div class="result-icon">⚓</div>
        <div class="result-title">Did Not Survive</div>
        <div class="result-message">
            The passenger would likely <strong>not have survived</strong> the voyage.
            <br/>
            <span style="opacity:0.5;font-size:0.85rem;">
                Based on the provided passenger details and historical data analysis.
            </span>
        </div>
        <div class="result-decoration">⚓</div>
    </div>
    """, unsafe_allow_html=True)
# ==========================================================
# ██████████████████████████████████████████████████████████
#
#            M A I N   A P P L I C A T I O N
#
# ██████████████████████████████████████████████████████████
# ==========================================================
# ----------------------------------------------------------
# 1. Inject Custom CSS
# ----------------------------------------------------------
inject_custom_css()
# ----------------------------------------------------------
# 2. Cinematic Intro (first visit only)
# ----------------------------------------------------------
if not st.session_state.intro_played:
    show_cinematic_intro()
    st.session_state.intro_played = True
# ----------------------------------------------------------
# 3. Animated Ocean Background (always present)
# ----------------------------------------------------------
show_ocean_background()
# ----------------------------------------------------------
# 4. Header
# ----------------------------------------------------------
show_header()
# ----------------------------------------------------------
# 5. Passenger Details Form
# ----------------------------------------------------------
with st.container(key="form_section"):
    # Section header
    st.markdown("""
    <div class="section-header">
        <span class="sec-icon">🎫</span>
        Passenger Details
    </div>
    """, unsafe_allow_html=True)
    # --- Row 1: Passenger Class & Gender ---
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        <div class="input-label">
            <span class="label-icon">🚢</span> Passenger Class
        </div>
        """, unsafe_allow_html=True)
        pclass = st.selectbox(
            "Passenger Class",
            options=[1, 2, 3],
            format_func=lambda x: {
                1: "1st Class — Upper Deck",
                2: "2nd Class — Middle Deck",
                3: "3rd Class — Lower Deck"
            }[x],
            label_visibility="collapsed",
            key="input_pclass"
        )
    with col2:
        st.markdown("""
        <div class="input-label">
            <span class="label-icon">👤</span> Gender
        </div>
        """, unsafe_allow_html=True)
        sex = st.selectbox(
            "Gender",
            options=["Male", "Female"],
            label_visibility="collapsed",
            key="input_sex"
        )
    # --- Row 2: Age & Fare ---
    col3, col4 = st.columns(2)
    with col3:
        st.markdown("""
        <div class="input-label">
            <span class="label-icon">⏳</span> Age
        </div>
        """, unsafe_allow_html=True)
        age = st.number_input(
            "Age",
            min_value=0,
            max_value=100,
            value=25,
            label_visibility="collapsed",
            key="input_age"
        )
    with col4:
        st.markdown("""
        <div class="input-label">
            <span class="label-icon">🎫</span> Ticket Fare (£)
        </div>
        """, unsafe_allow_html=True)
        fare = st.number_input(
            "Ticket Fare",
            min_value=0.0,
            value=32.0,
            label_visibility="collapsed",
            key="input_fare"
        )
    # --- Row 3: Siblings & Parents ---
    col5, col6 = st.columns(2)
    with col5:
        st.markdown("""
        <div class="input-label">
            <span class="label-icon">👥</span> Siblings / Spouses
        </div>
        """, unsafe_allow_html=True)
        sibsp = st.number_input(
            "Siblings / Spouses Aboard",
            min_value=0,
            max_value=10,
            value=0,
            label_visibility="collapsed",
            key="input_sibsp"
        )
    with col6:
        st.markdown("""
        <div class="input-label">
            <span class="label-icon">👨‍👩‍👧</span> Parents / Children
        </div>
        """, unsafe_allow_html=True)
        parch = st.number_input(
            "Parents / Children Aboard",
            min_value=0,
            max_value=10,
            value=0,
            label_visibility="collapsed",
            key="input_parch"
        )
    # --- Row 4: Embarked Port (full width) ---
    st.markdown("""
    <div class="input-label">
        <span class="label-icon">📍</span> Port of Embarkation
    </div>
    """, unsafe_allow_html=True)
    embarked = st.selectbox(
        "Embarked Port",
        options=["C", "Q", "S"],
        format_func=lambda x: {
            "C": "Cherbourg, France",
            "Q": "Queenstown, Ireland",
            "S": "Southampton, England"
        }[x],
        label_visibility="collapsed",
        key="input_embarked"
    )
# ----------------------------------------------------------
# 6. Predict Button
# ----------------------------------------------------------
with st.container(key="button_section"):
    predict_clicked = st.button(
        "⚓   PREDICT  SURVIVAL",
        key="predict_btn",
        use_container_width=True
    )
# ----------------------------------------------------------
# 7. Prediction Logic (BACKEND — UNCHANGED)
# ----------------------------------------------------------
if predict_clicked:
    # === Encode User Input (same as original) ===
    # Gender Encoding
    if sex == "Male":
        sex_encoded = 1
    else:
        sex_encoded = 0
    # Embarked Encoding
    if embarked == "C":
        embarked_encoded = 0
    elif embarked == "Q":
        embarked_encoded = 1
    else:
        embarked_encoded = 2
    # === Build Input Vector ===
    input_data = [[
        pclass,
        sex_encoded,
        age,
        sibsp,
        parch,
        fare,
        embarked_encoded
    ]]
    # === Run Model Prediction ===
    prediction = model.predict(input_data)
    # === Store Result ===
    st.session_state.prediction_made = True
    st.session_state.prediction_result = prediction[0]
# ----------------------------------------------------------
# 8. Display Result
# ----------------------------------------------------------
if st.session_state.prediction_made:
    with st.container(key="result_section"):
        if st.session_state.prediction_result == 1:
            show_survived_result()
        else:
            show_not_survived_result()
# ----------------------------------------------------------
# 9. Footer
# ----------------------------------------------------------
st.markdown("""
<div class="app-footer">
    RMS Titanic <span>•</span> April 15, 1912 <span>•</span> Machine Learning Prediction System
</div>
""", unsafe_allow_html=True)
