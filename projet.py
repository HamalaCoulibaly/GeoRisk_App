import streamlit as st
import pandas as pd
import numpy as np
import time
import matplotlib.pyplot as plt
import seaborn as sns
import folium
from folium.plugins import HeatMap
from streamlit_folium import st_folium

# Machine Learning
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, label_binarize
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# --- CONFIGURATION DE LA PAGE ---
st.set_page_config(page_title="GeoRisk Tanger", page_icon="🌍", layout="wide", initial_sidebar_state="expanded")

# --- CSS PERSONNALISÉ (POLICE AGRANDIE, NOUVEAU FOND & CORRECTION SELECTBOX) ---
def local_css():
    st.markdown("""
    <style>
        /* Nouveau fond de page (Gris-bleu élégant pour un meilleur contraste) */
        [data-testid="stAppViewContainer"] {
            background-color: #E2E8F0;
        }

        /* Forcer le texte global en très sombre et AGRANDIR LA POLICE */
        /* On exclut les divs des menus déroulants pour ne pas casser leur affichage */
        p, span, li, label, div:not([data-baseweb="select"] div):not([data-baseweb="menu"] div) {
            color: #0F172A !important;
            font-size: 1.15rem !important; 
            line-height: 1.6;
        }

        /* --- CORRECTION DES MENUS DÉROULANTS (Selectbox) --- */
        /* Fond du menu déroulant */
        [data-baseweb="popover"], 
        [data-baseweb="menu"],
        ul[data-baseweb="menu"] {
            background-color: #1e293b !important; 
            border: 1px solid #475569 !important;
        }

        /* Forcer le texte en blanc absolu pour tous les éléments du menu */
        [data-baseweb="select"] div,
        [data-baseweb="menu"] *,
        li[data-baseweb="menu-item"] span {
            color: #ffffff !important; 
        }

        /* Option survolée ou sélectionnée en BLEU CIEL */
        [aria-selected="true"],
        li[data-baseweb="menu-item"]:hover,
        li[data-baseweb="menu-item"]:hover * {
            background-color: #38bdf8 !important; /* Bleu ciel */
            color: #ffffff !important;
        }

        /* Forcer le texte de la barre latérale en sombre */
        [data-testid="stSidebar"] {
            background-color: #f8fafc !important;
            border-right: 1px solid #cbd5e1;
        }
        
        /* Style des Titres (Plus grands et bien visibles) */
        h1 {
            color: #1E3A8A !important;
            font-family: 'Helvetica Neue', sans-serif;
            font-weight: 800;
            text-shadow: 1px 1px 2px rgba(0,0,0,0.1);
            font-size: 3.2rem !important;
        }
        h2 {
            color: #2563EB !important;
            font-family: 'Helvetica Neue', sans-serif;
            font-size: 2.2rem !important;
            margin-top: 1rem !important;
        }
        h3 {
            color: #2563EB !important;
            font-family: 'Helvetica Neue', sans-serif;
            font-size: 1.6rem !important;
        }

        /* Styliser les métriques (KPIs) */
        [data-testid="stMetric"] {
            background-color: white !important;
            border-radius: 12px;
            padding: 20px !important;
            box-shadow: 0 4px 10px rgba(0, 0, 0, 0.08);
            border-left: 6px solid #2563EB;
        }
        [data-testid="stMetricLabel"] {
            color: #475569 !important;
            font-size: 1.2rem !important;
            font-weight: bold !important;
        }
        [data-testid="stMetricValue"] {
            color: #0F172A !important;
            font-size: 2.5rem !important;
            font-weight: 900 !important;
        }

        /* Styliser les boutons */
        div.stButton > button:first-child {
            background-color: #2563EB !important;
            color: white !important;
            border-radius: 8px;
            padding: 0.8rem 1.5rem !important;
            font-size: 1.2rem !important;
            font-weight: bold;
            border: none;
            transition: all 0.3s ease;
            width: 100%;
        }
        div.stButton > button:first-child:hover {
            background-color: #1D4ED8 !important;
            transform: translateY(-2px);
            box-shadow: 0 6px 12px rgba(37, 99, 235, 0.3);
        }

        /* Styliser les boîtes d'information */
        div.stInfo {
            background-color: #EFF6FF !important;
            border-left-color: #3B82F6 !important;
            padding: 1.5rem !important;
        }
        
        /* Ajuster les onglets */
        .stTabs [data-baseweb="tab"] {
            font-size: 1.1rem !important;
            padding: 10px 20px;
        }
    </style>
    """, unsafe_allow_html=True)

local_css() # Application du CSS

# --- EN-TÊTE DU DASHBOARD ---
col_logo, col_titre = st.columns([1, 8])
with col_logo:
    st.write(" ") # Espace pour centrer
    st.markdown("<h1 style='text-align: center; font-size: 4rem; margin:0;'>🏔️</h1>", unsafe_allow_html=True)
with col_titre:
    st.title("GeoRisk - Tanger")
    st.markdown("**Plateforme IA d'Analyse et de Prédiction des Glissements de Terrain**")

# --- IMPORTATION DU FICHIER ---
st.sidebar.markdown("### 📁 1. Importer les données")
uploaded_file = st.sidebar.file_uploader("Chargez votre fichier CSV", type=['csv'])

# --- FONCTION DE PRÉTRAITEMENT GLOBALE ---
@st.cache_data
def load_and_prepare_data(df):
    def clean_target(val):
        if pd.isna(val): return np.nan
        val = str(val).upper().strip()
        if 'MOY' in val: return 'MOYENNEMENT_STABLE'
        if 'INSTABLE' in val: return 'INSTABLE'
        if 'STABLE' in val and 'MOY' not in val: return 'STABLE'
        return np.nan

    df['stabilite_clean'] = df['stabilite_terrain'].apply(clean_target)
    df_clean = df.dropna(subset=['stabilite_clean']).copy()
    
    X_raw = df_clean.select_dtypes(include=[np.number])
    if 'zone_id' in X_raw.columns:
        X_raw = X_raw.drop(columns=['zone_id'])
        
    y = df_clean['stabilite_clean']
    
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    class_names = le.classes_
    
    X_train, X_test, y_train, y_test = train_test_split(X_raw, y_encoded, test_size=0.25, random_state=42, stratify=y_encoded)
    
    imputer = SimpleImputer(strategy='median')
    X_train_imp = imputer.fit_transform(X_train)
    X_test_imp = imputer.transform(X_test)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_imp)
    X_test_scaled = scaler.transform(X_test_imp)
    
    return df, df_clean, X_raw, X_train_scaled, X_test_scaled, y_train, y_test, class_names, scaler, imputer

# --- MODÈLES ---
def get_models():
    return {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "SVM (RBF)": SVC(kernel='rbf', probability=True, random_state=42),
        "CatBoost": CatBoostClassifier(verbose=0, random_state=42),
        "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42),
        "LightGBM": LGBMClassifier(verbose=-1, random_state=42)
    }

if uploaded_file is None:
    st.info("👋 **Bienvenue sur GeoRisk !** Veuillez importer votre jeu de données géotechniques (CSV) dans le panneau de gauche pour démarrer le tableau de bord.")
    st.markdown("""
    **Ce que fait cette application :**
    * 🧹 Nettoyage automatique de vos données brutes.
    * 📊 Visualisations statistiques avancées (KDE, Violin Plots).
    * 🤖 Entraînement de 5 modèles d'Intelligence Artificielle de pointe.
    * 📍 Génération d'un SIG interactif avec carte de chaleur des risques.
    """)
else:
    df_raw = pd.read_csv(uploaded_file)
    df_raw, df_clean, X_raw, X_train_scaled, X_test_scaled, y_train, y_test, class_names, scaler, imputer = load_and_prepare_data(df_raw)
    models = get_models()
    
    num_cols = X_raw.columns.tolist()
    col_pente = 'pente_pct' if 'pente_pct' in num_cols else num_cols[0]
    col_alt = 'altitude' if 'altitude' in num_cols else (num_cols[1] if len(num_cols) > 1 else num_cols[0])
    col_hum = 'humidite_sol' if 'humidite_sol' in num_cols else (num_cols[2] if len(num_cols) > 2 else num_cols[0])

    # --- MENU DE NAVIGATION ---
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🧭 2. Navigation")
    menu = st.sidebar.radio("Choisissez un module :", 
        ["📊 1. Analyse & Nettoyage", 
         "🏆 2. IA - Tournoi des Modèles", 
         "🔬 3. IA - Diagnostic Avancé", 
         "🗺️ 4. SIG & Cartographie"]
    )

    # ==========================================
    # PAGE 1 : PRÉTRAITEMENT
    # ==========================================
    if menu == "📊 1. Analyse & Nettoyage":
        st.header("🔍 Diagnostic et Nettoyage des Données")
        
        # --- KPIs (Métriques) ---
        col1, col2, col3, col4 = st.columns(4)
        col1.metric(label="Lignes Totales (Brut)", value=len(df_raw))
        col2.metric(label="Valeurs Manquantes", value=df_raw.isna().sum().sum(), delta="- Corrigées", delta_color="normal")
        col3.metric(label="Lignes Utilisables", value=len(df_clean))
        col4.metric(label="Variables", value=X_raw.shape[1])
        
        st.markdown("<br>", unsafe_allow_html=True) # Espace

        # --- Onglets pour les données ---
        tab1, tab2 = st.tabs(["📄 Base de données Brute", "✨ Base de données Prête pour l'IA"])
        with tab1:
            st.dataframe(df_raw.head(15), use_container_width=True)
        with tab2:
            st.dataframe(df_clean.head(15), use_container_width=True)
            st.caption("Les données cibles (Stabilité) ont été uniformisées et les trous (NaN) imputés.")

        st.markdown("---")
        st.subheader("📈 Profilage Physiographique")
        
        # Design des graphiques avec un fond blanc
        sns.set_theme(style="whitegrid", rc={"axes.facecolor": "white", "figure.facecolor": "white"})
        
        row1_col1, row1_col2 = st.columns(2)
        with row1_col1:
            st.markdown(f"**Densité des risques en fonction de `{col_pente}`**")
            fig1, ax1 = plt.subplots(figsize=(6, 4))
            sns.kdeplot(data=df_clean, x=col_pente, hue='stabilite_clean', fill=True, common_norm=False, palette=['#4ade80', '#f87171', '#fbbf24'], ax=ax1)
            ax1.set_ylabel("Densité")
            st.pyplot(fig1)

        with row1_col2:
            st.markdown(f"**Distribution de `{col_alt}` par risque**")
            fig2, ax2 = plt.subplots(figsize=(6, 4))
            sns.violinplot(data=df_clean, x='stabilite_clean', y=col_alt, palette=['#4ade80', '#f87171', '#fbbf24'], inner="quartile", ax=ax2)
            ax2.set_xlabel("")
            st.pyplot(fig2)

        st.markdown("**Matrice Multivariée : Interactions Pente, Humidité et Altitude**")
        fig3, ax3 = plt.subplots(figsize=(10, 4))
        sns.scatterplot(data=df_clean, x=col_pente, y=col_hum, hue='stabilite_clean', size=col_alt, sizes=(50, 400), alpha=0.8, palette=['#4ade80', '#f87171', '#fbbf24'], ax=ax3)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', prop={'size': 12})
        st.pyplot(fig3)

    # ==========================================
    # PAGE 2 : COMPARAISON DES MODÈLES
    # ==========================================
    elif menu == "🏆 2. IA - Tournoi des Modèles":
        st.header("🏆 Benchmarking des Modèles Machine Learning")
        st.write("Entraînement simultané de plusieurs algorithmes pour identifier le plus performant sur notre zone d'étude.")
        
        if st.button("🚀 Lancer l'entraînement intensif"):
            results = []
            progress_bar = st.progress(0)
            
            with st.spinner('Entraînement des modèles en cours (cela peut prendre quelques secondes)...'):
                for i, (name, model) in enumerate(models.items()):
                    start_time = time.time()
                    model.fit(X_train_scaled, y_train)
                    y_pred = model.predict(X_test_scaled)
                    
                    acc = accuracy_score(y_test, y_pred)
                    report = classification_report(y_test, y_pred, target_names=class_names, output_dict=True)
                    recall_risk = report['INSTABLE']['recall'] if 'INSTABLE' in report else 0
                    
                    results.append({'Modèle': name, 'Précision Globale': acc, 'Capacité à détecter les Instabilités': recall_risk, 'Temps (s)': time.time() - start_time})
                    progress_bar.progress((i + 1) / len(models))
            
            st.success("✅ Entraînement terminé avec succès !")
            
            df_results = pd.DataFrame(results)
            
            # KPI du meilleur modèle
            best_model_name = df_results.loc[df_results['Précision Globale'].idxmax()]['Modèle']
            st.metric("🏆 Meilleur Modèle Actuel", best_model_name)

            st.dataframe(df_results.style.format({"Précision Globale": "{:.2%}", "Capacité à détecter les Instabilités": "{:.2%}", "Temps (s)": "{:.3f}"})
                         .highlight_max(axis=0, color='#dcfce7', subset=['Précision Globale', 'Capacité à détecter les Instabilités']), use_container_width=True)
            
            fig, ax = plt.subplots(figsize=(10, 4))
            df_melt = df_results.melt(id_vars="Modèle", value_vars=["Précision Globale", "Capacité à détecter les Instabilités"])
            sns.barplot(x="Modèle", y="value", hue="variable", data=df_melt, palette="Blues", ax=ax)
            ax.set_ylim(0, 1.1)
            ax.set_ylabel("Score (0 à 1)", fontsize=12)
            plt.xticks(fontsize=12)
            st.pyplot(fig)

    # ==========================================
    # PAGE 3 : ÉVALUATION AVANCÉE
    # ==========================================
    elif menu == "🔬 3. IA - Diagnostic Avancé":
        st.header("🔬 Diagnostic Approfondi de l'IA")
        
        col_select, _ = st.columns([1, 2])
        with col_select:
            choix_modele = st.selectbox("Sélectionnez le modèle à auditer :", list(models.keys()))
        
        model = models[choix_modele]
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Matrice de Confusion**")
            cm = confusion_matrix(y_test, y_pred)
            fig_cm, ax_cm = plt.subplots(figsize=(6, 5))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names, ax=ax_cm, cbar=False, annot_kws={"size": 14})
            plt.ylabel('Vraie Classe (Terrain)', fontsize=12)
            plt.xlabel('Prédiction IA', fontsize=12)
            st.pyplot(fig_cm)
            
        with col2:
            st.markdown("**Courbe ROC Multi-classes**")
            y_test_bin = label_binarize(y_test, classes=[0, 1, 2])
            y_score = model.predict_proba(X_test_scaled)
            fig_roc, ax_roc = plt.subplots(figsize=(6, 5))
            colors = ['#ef4444', '#f59e0b', '#10b981']
            for i, color in zip(range(y_test_bin.shape[1]), colors):
                fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
                ax_roc.plot(fpr, tpr, color=color, lw=3, label=f'{class_names[i]} (AUC = {auc(fpr, tpr):.2f})')
            ax_roc.plot([0, 1], [0, 1], 'k--', lw=2, alpha=0.5)
            ax_roc.legend(loc="lower right", fontsize=11)
            st.pyplot(fig_roc)

    # ==========================================
    # PAGE 4 : CARTE DE TANGER
    # ==========================================
    elif menu == "🗺️ 4. SIG & Cartographie":
        st.header("🗺️ Système d'Information Géographique (Tanger)")
        st.markdown("""
        **Projection des résultats de l'IA sur l'espace géographique réel.** Utilisez le bouton des calques en haut à droite de la carte pour changer le fond (Satellite, Relief) et filtrer les données.
        """)
        
        col_m, _ = st.columns([1, 2])
        with col_m:
            choix_modele_carte = st.selectbox("Moteur IA utilisé pour la cartographie :", list(models.keys()))
        
        best_model = models[choix_modele_carte]
        best_model.fit(X_train_scaled, y_train)
        
        X_all_scaled = scaler.transform(imputer.transform(X_raw))
        df_map = df_clean.copy()
        df_map['Prediction_IA'] = [class_names[p] for p in best_model.predict(X_all_scaled)]
        
        tanger_lat, tanger_lon = 35.7595, -5.8340
        m = folium.Map(location=[tanger_lat, tanger_lon], zoom_start=11, tiles=None)
        
        folium.TileLayer('OpenStreetMap', name='🗺️ Plan Standard').add_to(m)
        folium.TileLayer(
            tiles='https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
            attr='Esri', name='🛰️ Vue Satellite', overlay=False, control=True
        ).add_to(m)
        folium.TileLayer('OpenTopoMap', name='⛰️ Relief Topographique').add_to(m)

        fg_instable = folium.FeatureGroup(name='🔴 Alerte : Instable', show=True)
        fg_moyen = folium.FeatureGroup(name='🟠 Attention : Moyen', show=True)
        fg_stable = folium.FeatureGroup(name='🟢 Sécurisé : Stable', show=False)
        
        heat_data = []
        
        for idx, row in df_map.iterrows():
            if 'latitude' in row and 'longitude' in row and not pd.isna(row['latitude']):
                lat, lon = row['latitude'], row['longitude']
                pred = row['Prediction_IA']
                
                if pred == 'INSTABLE': color = 'red'; fill_color = '#ef4444'
                elif pred == 'MOYENNEMENT_STABLE': color = 'orange'; fill_color = '#f59e0b'
                else: color = 'green'; fill_color = '#10b981'
                
                pente_val = row.get(col_pente, 0)
                alt_val = row.get(col_alt, 0)

                popup_html = f"""
                <div style="width: 200px; font-family: 'Helvetica Neue', sans-serif;">
                    <h4 style="margin-bottom: 5px; color: #1E3A8A; font-size: 16px;">Relevé {idx}</h4>
                    <hr style="margin: 5px 0;">
                    <b style="font-size: 15px;">Risque IA:</b> <span style="color: {color}; font-weight: 800; font-size: 15px;">{pred}</span><br>
                    <div style="background-color: #f1f5f9; padding: 8px; margin-top: 8px; border-radius: 5px; font-size: 14px;">
                        <b>Pente:</b> {pente_val:.1f}%<br>
                        <b>Altitude:</b> {alt_val:.1f} m
                    </div>
                </div>
                """
                
                marker = folium.CircleMarker(
                    location=[lat, lon], radius=6, color=color, weight=2, fill=True, fill_color=fill_color, fill_opacity=0.9,
                    popup=folium.Popup(popup_html, max_width=300), tooltip=f"Risque : {pred}"
                )
                
                if pred == 'INSTABLE':
                    marker.add_to(fg_instable)
                    heat_data.append([lat, lon])
                elif pred == 'MOYENNEMENT_STABLE':
                    marker.add_to(fg_moyen)
                else:
                    marker.add_to(fg_stable)
                    
        if heat_data:
            HeatMap(heat_data, name='🔥 Heatmap des Dangers', radius=22, blur=15, max_zoom=13, gradient={0.4: 'yellow', 0.6: 'orange', 1: 'red'}).add_to(m)

        fg_instable.add_to(m)
        fg_moyen.add_to(m)
        fg_stable.add_to(m)
        folium.LayerControl(position='topright', collapsed=False).add_to(m)
            
        st_folium(m, use_container_width=True, height=650)