"""OPCVM Radar - collecte des statistiques hebdomadaires AMMC depuis data.gov.ma.

Telecharge les fichiers de chaque annee dans data/raw/<annee>/ puis ecrit
data/rapport_structure.csv : une ligne par feuille Excel (taille, premieres cellules).

Installation : pip install requests pandas openpyxl xlrd
Usage        : python collecte_opcvm.py
               python collecte_opcvm.py --annees 2026
"""

import argparse
import io
import re
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests

BASE_URL = "https://data.gov.ma/data"
SLUG = "stat-hebdo-opcvm-{annee}"
EXTENSIONS = (".xls", ".xlsx", ".zip")


def lister_ressources(session, base_url, annee):
    """Interroge l'API CKAN et renvoie les ressources de la fiche d'une annee."""
    reponse = session.get(
        f"{base_url}/api/3/action/package_show",
        params={"id": SLUG.format(annee=annee)},
        timeout=60,
    )
    reponse.raise_for_status()
    contenu = reponse.json()
    if not contenu.get("success"):
        raise RuntimeError(f"L'API a refuse la fiche {annee}")
    return contenu["result"]["resources"]


def nom_fichier(url):
    nom = url.split("?")[0].rstrip("/").split("/")[-1]
    return re.sub(r"[^A-Za-z0-9._-]", "_", nom)


def format_reel(octets):
    """Detecte le vrai format : l'extension publiee peut etre fausse."""
    if octets.startswith(b"\xd0\xcf\x11\xe0"):
        return "xls"
    if octets.startswith(b"PK"):
        with zipfile.ZipFile(io.BytesIO(octets)) as archive:
            return "xlsx" if "xl/workbook.xml" in archive.namelist() else "zip"
    return None


def enregistrer(octets, nom, dossier):
    """Ecrit un classeur, ou extrait les classeurs d'une archive ZIP."""
    fmt = format_reel(octets)
    if fmt is None:
        raise ValueError("ni Excel ni ZIP (page d'erreur ?)")
    if fmt == "zip":
        chemins = []
        with zipfile.ZipFile(io.BytesIO(octets)) as archive:
            for membre in archive.namelist():
                if membre.lower().endswith((".xls", ".xlsx")):
                    # Seul le nom final est garde : aucun chemin de l'archive n'est suivi.
                    interne = nom_fichier(membre.replace("\\", "/"))
                    chemins += enregistrer(archive.read(membre), interne, dossier)
        return chemins
    chemin = dossier / f"{Path(nom).stem}.{fmt}"
    chemin.write_bytes(octets)
    return [chemin]


def inspecter(chemin, annee):
    """Decrit chaque feuille d'un classeur."""
    moteur = "xlrd" if chemin.suffix == ".xls" else "openpyxl"
    feuilles = pd.read_excel(chemin, sheet_name=None, header=None, engine=moteur)
    lignes = []
    for nom_feuille, table in feuilles.items():
        textes = [str(v).strip() for v in table.head(15).to_numpy().ravel() if pd.notna(v)]
        lignes.append({
            "annee": annee,
            "fichier": chemin.name,
            "feuille": nom_feuille,
            "nb_lignes": table.shape[0],
            "nb_colonnes": table.shape[1],
            "premieres_cellules": " | ".join(textes[:20]),
        })
    return lignes


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--annees", nargs="+", type=int, default=[2023, 2024, 2025, 2026])
    parser.add_argument("--sortie", type=Path, default=Path("data"))
    parser.add_argument("--base-url", default=BASE_URL)
    args = parser.parse_args()

    session = requests.Session()
    session.headers["User-Agent"] = "opcvm-radar (projet etudiant)"
    rapport, erreurs = [], []

    for annee in args.annees:
        dossier = args.sortie / "raw" / str(annee)
        dossier.mkdir(parents=True, exist_ok=True)
        try:
            ressources = lister_ressources(session, args.base_url, annee)
        except (requests.RequestException, RuntimeError, ValueError) as exc:
            erreurs.append(f"{annee} : {exc}")
            continue
        print(f"{annee} : {len(ressources)} ressources")

        for ressource in ressources:
            url = ressource.get("url", "")
            nom = nom_fichier(url)
            if not nom.lower().endswith(EXTENSIONS):
                erreurs.append(f"{annee} ignore : {url}")
                continue
            try:
                reponse = session.get(url, timeout=120)
                reponse.raise_for_status()
                for chemin in enregistrer(reponse.content, nom, dossier):
                    rapport += inspecter(chemin, annee)
            except Exception as exc:  # un fichier defectueux ne doit pas tout arreter
                erreurs.append(f"{annee} {nom} : {exc}")
            time.sleep(0.5)  # menage le portail

    args.sortie.mkdir(parents=True, exist_ok=True)
    if rapport:
        table = pd.DataFrame(rapport).drop_duplicates(["annee", "fichier", "feuille"])
        table.to_csv(args.sortie / "rapport_structure.csv", index=False, encoding="utf-8-sig")
        print(f"\n{table['fichier'].nunique()} classeurs lus, {len(table)} feuilles")
        print("\nFeuilles les plus frequentes :")
        print(table["feuille"].value_counts().head(15).to_string())
    if erreurs:
        (args.sortie / "erreurs.txt").write_text("\n".join(erreurs), encoding="utf-8")
        print(f"\n{len(erreurs)} probleme(s), voir {args.sortie / 'erreurs.txt'}")
    if not rapport:
        sys.exit("Aucun classeur lu.")


if __name__ == "__main__":
    main()
