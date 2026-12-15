# OPCVM Radar

Quelles categories d'OPCVM (fonds d'investissement) risquent une **decollecte nette**
(souscriptions < rachats) la semaine prochaine ?

Donnees : statistiques hebdomadaires des OPCVM (AMMC), portail data.gov.ma
Fiche : https://www.data.gov.ma/data/fr/dataset/stat-hebdo-opcvm-2026

## Architecture

| Etape | Fichier | Role |
|---|---|---|
| Collecte | `collecte_opcvm.py` | Telecharge les classeurs Excel via l'API CKAN de data.gov.ma |
| Conversion | `preparer_csv.py` | Extrait les tableaux, controle la qualite, produit `data/opcvm_hebdo.csv` |
| Flux + Bronze/Silver | `01_streaming_bronze_silver.py` | Structured Streaming (une semaine = un fichier), Spark SQL |
| Gold + modele | `02_modele_gold.py` | Table Gold, Spark MLlib, comparaison aux references, radar |
| Interface | `app.py` | Streamlit : radar, historique, fiabilite |

## Lancer le projet

1. Environnement : `pip install -r requirements.txt`
2. Donnees (optionnel, le CSV est deja dans le depot) :
   `python collecte_opcvm.py` puis `python preparer_csv.py`
3. Spark (Databricks Free Edition) : importer `01_streaming_bronze_silver.py` puis
   `02_modele_gold.py` comme notebooks, deposer `data/opcvm_hebdo.csv` dans le volume
   `workspace.default.opcvm`, executer 01 puis 02.
4. Recuperer les 4 CSV produits par 02 (volume `opcvm/resultats`) et les placer dans `data/resultats/`.
5. Interface : `streamlit run app.py`

## Limites

Peu d'historique (environ 4 ans), signal modeste (surtout sur les actions), aucune variable
de marche externe. Voir l'onglet « Fiabilite du modele » et le rapport.