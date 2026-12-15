"""OPCVM Radar - interface de consultation.

Le calcul est fait par Spark (notebooks 01 et 02) ; cette interface lit les tables Gold
exportees dans data/resultats/ et l'historique data/opcvm_hebdo.csv.

Lancer :  streamlit run app.py
"""
from pathlib import Path

import pandas as pd
import streamlit as st

RACINE = Path(__file__).parent
RESULTATS = RACINE / "data" / "resultats"
HISTORIQUE = RACINE / "data" / "opcvm_hebdo.csv"
PICTO = {"Eleve": "🔴", "Moyen": "🟠", "Faible": "🟢"}

st.set_page_config(page_title="OPCVM Radar", page_icon="📡", layout="wide")


@st.cache_data
def charger():
    radar = pd.read_csv(RESULTATS / "radar.csv", parse_dates=["derniere_semaine", "semaine_predite"])
    backtest = pd.read_csv(RESULTATS / "backtest.csv", parse_dates=["date"])
    test = pd.read_csv(RESULTATS / "metriques_test.csv")
    histo = pd.read_csv(HISTORIQUE, parse_dates=["date"])
    histo["taux_flux_pct"] = 100 * histo["flux_net"] / histo["actif_net"]
    return radar, backtest, test, histo


try:
    radar, backtest, metriques, histo = charger()
except FileNotFoundError as e:
    st.error(f"Fichier introuvable : {e.filename}. Executez d'abord les notebooks 01 et 02 "
             "puis placez leurs exports dans data/resultats/.")
    st.stop()

st.title("📡 OPCVM Radar")
st.caption("Quelles categories d'OPCVM risquent une decollecte nette (souscriptions < rachats) "
           "la semaine prochaine ? Source : statistiques hebdomadaires AMMC, data.gov.ma.")

onglet_radar, onglet_histo, onglet_fiabilite = st.tabs(["Radar", "Historique", "Fiabilite du modele"])

# ---------------------------------------------------------------- Radar
with onglet_radar:
    derniere = radar["derniere_semaine"].max().date()
    prevue = radar["semaine_predite"].max().date()
    st.subheader(f"Semaine du {prevue} (donnees connues jusqu'au {derniere})")
    if radar["fin_de_trimestre_predite"].max() == 1:
        st.info("La semaine predite est une fin de trimestre : historiquement, les decollectes "
                "y sont beaucoup plus frequentes.")
    colonnes = st.columns(3)
    for i, ligne in enumerate(radar.sort_values("proba_decollecte", ascending=False).itertuples()):
        with colonnes[i % 3]:
            st.metric(f"{PICTO.get(ligne.niveau_risque, '')} {ligne.categorie}",
                      f"{ligne.proba_decollecte:.0%}",
                      help=f"Niveau de risque : {ligne.niveau_risque}. "
                           f"Flux de la derniere semaine : {ligne.taux_flux_pct_cette_semaine:+.2f} % de l'actif net.")
    st.bar_chart(radar.set_index("categorie")["proba_decollecte"], horizontal=True)
    st.caption("Probabilite estimee que les rachats depassent les souscriptions. "
               "🔴 >= 60 %   🟠 45-60 %   🟢 < 45 %. Indicateur d'aide a la decision, pas une certitude.")

# ---------------------------------------------------------------- Historique
with onglet_histo:
    categorie = st.selectbox("Categorie", sorted(histo["categorie"].unique()))
    h = histo[histo["categorie"] == categorie].sort_values("date")
    c1, c2, c3 = st.columns(3)
    c1.metric("Semaines observees", len(h))
    c2.metric("Semaines en decollecte", f"{(h['flux_net'] < 0).mean():.0%}")
    c3.metric("Flux net cumule", f"{h['flux_net'].sum() / 1e9:+.1f} Md DH")
    st.markdown("**Flux net hebdomadaire (% de l'actif net)**")
    st.line_chart(h.set_index("date")["taux_flux_pct"])
    st.markdown("**Actif net (Md DH)**")
    st.line_chart((h.set_index("date")["actif_net"] / 1e9))
    st.dataframe(h.tail(12)[["date", "actif_net", "souscriptions", "rachats", "flux_net"]]
                 .sort_values("date", ascending=False), hide_index=True)

# ---------------------------------------------------------------- Fiabilite
with onglet_fiabilite:
    st.subheader("Le modele bat-il des regles simples ?")
    st.dataframe(metriques.rename(columns={"modele": "Modele", "exactitude": "Exactitude",
                                           "precision": "Precision", "rappel": "Rappel",
                                           "auc": "AUC", "n": "Exemples"}), hide_index=True)
    st.caption("Test chronologique : les semaines les plus recentes, jamais vues a l'entrainement. "
               "Persistance = « la semaine prochaine ressemble a celle-ci » ; "
               "majoritaire = classe la plus frequente de la categorie ; "
               "calendrier = classe la plus frequente par categorie et fin de trimestre.")
    par_cat = (backtest.assign(juste=(backtest["prediction"] == backtest["cible"]))
               .groupby("categorie").agg(exactitude=("juste", "mean"), semaines=("juste", "size")))
    st.markdown("**Exactitude par categorie (test)**")
    st.bar_chart(par_cat["exactitude"])
    st.warning("Limites : environ 4 ans de donnees hebdomadaires (quelques centaines d'exemples de test), "
               "donc une marge d'incertitude d'environ 6 points ; signal modeste, surtout sur les actions "
               "(proche du hasard) ; le calendrier et l'historique recent des flux expliquent l'essentiel ; "
               "aucune variable de marche externe (taux, bourse) n'est utilisee.")