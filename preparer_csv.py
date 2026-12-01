"""OPCVM Radar - convertit les classeurs AMMC en un seul CSV propre.

Entree  : data/raw/<annee>/*.xls(x)   (produit par collecte_opcvm.py)
Sorties : data/opcvm_hebdo.csv        une ligne par (date, categorie)
          data/controle_qualite.txt   doublons, conflits, trous, incoherences

Installation : pip install pandas openpyxl xlrd
Usage        : python preparer_csv.py
"""

import argparse
import datetime as dt
import re
import sys
import unicodedata
import zipfile
from collections import defaultdict
from pathlib import Path

import pandas as pd

CATEGORIES = {
    "actions": "Actions",
    "diversifies": "Diversifiés",
    "monetaire": "Monétaire",
    "obligations ct": "Obligations CT",
    "obligations mlt": "Obligations MLT",
    "contractuel": "Contractuel",
}
TITRE = re.compile(r"HEBDOMADAIRES\s+AU\s+(\d{2})/(\d{2})/(\d{4})", re.IGNORECASE)
DATE_NOM = re.compile(r"(\d{2})[-._]?(\d{2})[-._]?(20\d{2}|\d{2})")


def normaliser(valeur):
    """Minuscules, sans accents ni espaces multiples."""
    if not isinstance(valeur, str):
        return ""
    sans_accents = unicodedata.normalize("NFKD", valeur).encode("ascii", "ignore").decode()
    return " ".join(sans_accents.lower().split())


def construire_date(jour, mois, annee):
    annee = int(annee) + (2000 if len(annee) == 2 else 0)
    try:
        return dt.date(annee, int(mois), int(jour))
    except ValueError:
        return None


def date_du_titre(chemin, grille):
    """Cherche 'HEBDOMADAIRES AU jj/mm/aaaa' dans les cellules et les zones de texte."""
    textes = [" ".join(v for v in grille.to_numpy().ravel() if isinstance(v, str))]
    if chemin.suffix.lower() == ".xlsx":
        with zipfile.ZipFile(chemin) as archive:
            for nom in archive.namelist():
                if nom.startswith("xl/") and nom.endswith(".xml"):
                    xml = archive.read(nom).decode("utf-8", "ignore")
                    textes.append(re.sub(r"<[^>]+>", "", xml))
    else:
        octets = chemin.read_bytes()
        textes += [octets.decode("latin-1"), octets.decode("utf-16-le", "ignore"),
                   octets[1:].decode("utf-16-le", "ignore")]
    dates = {construire_date(*m) for t in textes for m in TITRE.findall(t)}
    dates.discard(None)
    # Plusieurs dates differentes = ambigu, on se rabat sur le nom du fichier.
    return dates.pop() if len(dates) == 1 else None


def date_du_nom(chemin):
    m = DATE_NOM.search(chemin.stem)
    return construire_date(*m.groups()) if m else None


def trouver_entete(grille, section):
    """Renvoie (ligne, {libelle: colonne}) de l'entete 'Categorie' d'une section."""
    debut = None
    for i, ligne in enumerate(grille.itertuples(index=False)):
        cellules = [normaliser(v) for v in ligne]
        if debut is None:
            if any(c.startswith(section) for c in cellules):
                debut = i
        elif "categorie" in cellules:
            return i, {c: j for j, c in enumerate(cellules) if c}
    raise ValueError(f"section introuvable : {section}")


def lignes_sous(grille, ligne, colonne, nombre=12):
    """Parcourt les lignes sous un entete : (libelle normalise, ligne)."""
    for i in range(ligne + 1, min(ligne + 1 + nombre, len(grille))):
        libelle = normaliser(grille.iat[i, colonne]).rstrip("0123456789 ")
        yield libelle, grille.iloc[i]


def verifier_somme(valeurs, total, quoi):
    if abs(sum(valeurs) - total) > max(1.0, abs(total) * 1e-6):
        raise ValueError(f"somme des categories differente du total ({quoi})")


def extraire(grille):
    """Renvoie {categorie: valeurs} pour un classeur."""
    donnees = defaultdict(dict)

    ligne, cols = trouver_entete(grille, "actif net par categorie")
    total_actif = None
    for libelle, valeurs in lignes_sous(grille, ligne, cols["categorie"]):
        if libelle == "total":
            total_actif = float(valeurs.iloc[cols["montant"]])
            break
        if libelle in CATEGORIES:
            donnees[libelle].update(
                nb_opcvm=int(valeurs.iloc[cols["nombre opcvm"]]),
                actif_net=float(valeurs.iloc[cols["montant"]]),
                variation_hebdo_pct=float(valeurs.iloc[cols["variation hebdomadaire"]]),
            )

    ligne, cols = trouver_entete(grille, "indices de performance")
    for libelle, valeurs in lignes_sous(grille, ligne, cols["categorie"]):
        if libelle in CATEGORIES:
            donnees[libelle]["indice"] = pd.to_numeric(valeurs.iloc[cols["indices"]], errors="coerce")

    # Seules les colonnes nommees sont lues : une colonne sans titre traine dans le classeur.
    ligne, cols = trouver_entete(grille, "souscriptions et rachats")
    totaux = {}
    for libelle, valeurs in lignes_sous(grille, ligne, cols["categorie"], 4):
        for champ in ("souscriptions", "rachats"):
            if libelle == f"volume de {champ}":
                for categorie in CATEGORIES:
                    donnees[categorie][champ] = float(valeurs.iloc[cols[categorie]])
                totaux[champ] = float(valeurs.iloc[cols["total"]])

    attendus = {"nb_opcvm", "actif_net", "variation_hebdo_pct", "souscriptions", "rachats"}
    for categorie in CATEGORIES:
        manquants = {c for c in attendus if pd.isna(donnees[categorie].get(c))}
        if manquants:
            raise ValueError(f"{categorie} : valeurs manquantes {sorted(manquants)}")
    verifier_somme([donnees[c]["actif_net"] for c in CATEGORIES], total_actif, "actif net")
    for champ in ("souscriptions", "rachats"):
        verifier_somme([donnees[c][champ] for c in CATEGORIES], totaux[champ], champ)
    return donnees


def signature(donnees):
    return tuple(round(donnees[c][k], 0) for c in CATEGORIES
                 for k in ("actif_net", "souscriptions", "rachats"))


def priorite(candidat):
    """'Annule et remplace' d'abord, puis le suffixe _N le plus eleve."""
    nom = candidat["fichier"].stem.lower()
    suffixe = re.search(r"_(\d)$", nom)
    return ("annule" in nom, int(suffixe.group(1)) if suffixe else -1, nom)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--entree", type=Path, default=Path("data/raw"))
    parser.add_argument("--sortie", type=Path, default=Path("data"))
    args = parser.parse_args()

    fichiers = sorted(p for p in args.entree.rglob("*") if p.suffix.lower() in (".xls", ".xlsx"))
    if not fichiers:
        sys.exit(f"Aucun classeur dans {args.entree}")

    par_date = defaultdict(list)
    rejets, dates_divergentes = [], []
    for chemin in fichiers:
        try:
            moteur = "xlrd" if chemin.suffix.lower() == ".xls" else "openpyxl"
            grille = pd.read_excel(chemin, sheet_name=0, header=None, engine=moteur)
            titre, nom = date_du_titre(chemin, grille), date_du_nom(chemin)
            date = titre or nom
            if date is None:
                raise ValueError("date introuvable")
            if titre and nom and titre != nom:
                dates_divergentes.append(f"{chemin.name} : titre {titre}, nom {nom} (titre retenu)")
            # Extraire avant de toucher par_date : un echec ne doit pas creer une date vide.
            donnees = extraire(grille)
            par_date[date].append({"fichier": chemin, "donnees": donnees,
                                   "source_date": "titre" if titre else "nom"})
        except Exception as exc:  # on journalise et on continue
            rejets.append(f"{chemin.name} : {exc}")

    if not par_date:
        sys.exit("Aucun classeur exploitable :\n" + "\n".join(rejets[:10]))

    lignes, conflits, doublons = [], [], 0
    for date in sorted(par_date):
        candidats = sorted(par_date[date], key=priorite, reverse=True)
        doublons += len(candidats) - 1
        if len({signature(c["donnees"]) for c in candidats}) > 1:
            noms = ", ".join(c["fichier"].name for c in candidats)
            conflits.append(f"{date} : contenus differents ({noms}) ; retenu {candidats[0]['fichier'].name}")
        retenu = candidats[0]
        for cle, libelle in CATEGORIES.items():
            v = retenu["donnees"][cle]
            lignes.append({"date": date, "categorie": libelle, **v,
                           "flux_net": v["souscriptions"] - v["rachats"],
                           "source_date": retenu["source_date"],
                           "fichier_source": retenu["fichier"].name})

    table = pd.DataFrame(lignes)
    dates = sorted(par_date)
    trous = [f"entre {a} et {b} ({(b - a).days} jours)"
             for a, b in zip(dates, dates[1:]) if (b - a).days > 10]
    repetes = []
    vus = {}
    for date in dates:
        s = signature(sorted(par_date[date], key=priorite, reverse=True)[0]["donnees"])
        if s in vus:
            repetes.append(f"{vus[s]} et {date} : memes chiffres")
        vus[s] = date

    # Chainage : actif(t) / (1 + variation) doit redonner actif(t-1).
    ruptures = []
    for categorie, groupe in table.groupby("categorie"):
        g = groupe.sort_values("date").reset_index(drop=True)
        for i in range(1, len(g)):
            if (g.date[i] - g.date[i - 1]).days > 10:
                continue
            attendu = g.actif_net[i] / (1 + g.variation_hebdo_pct[i] / 100)
            ecart = abs(attendu / g.actif_net[i - 1] - 1)
            if ecart > 0.005:
                ruptures.append(f"{g.date[i]} {categorie} : ecart {ecart:.1%}")

    args.sortie.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.sortie / "opcvm_hebdo.csv", index=False, encoding="utf-8")

    resume = (f"Classeurs lus : {len(fichiers)}\nRejetes : {len(rejets)}\n"
              f"Semaines distinctes : {len(dates)} ({dates[0]} a {dates[-1]})\n"
              f"Doublons ecartes : {doublons}\nLignes du CSV : {len(table)}\n")
    sections = [("Rejets", rejets), ("Conflits", conflits), ("Dates divergentes", dates_divergentes),
                ("Semaines manquantes", trous), ("Chiffres repetes", repetes),
                ("Ruptures de chainage", ruptures)]
    detail = "".join(f"\n== {t} ({len(l)}) ==\n" + "".join(f"{x}\n" for x in l) for t, l in sections)
    (args.sortie / "controle_qualite.txt").write_text(resume + detail, encoding="utf-8")
    print(resume + "".join(f"{t} : {len(l)}\n" for t, l in sections[1:]))


if __name__ == "__main__":
    main()