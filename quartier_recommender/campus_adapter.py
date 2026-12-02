"""Interface vers le référentiel des campus EXISTANT d'UMaBot.

Le module ne possède PAS de référentiel de campus : il interroge un
`CampusProvider`. Le statut opérationnel (ex. Zokok-Laddéo = non opérationnel)
reste géré par le référentiel principal.

`ReferentielCampusAdapter` convertit des enregistrements existants (CSV ou
dictionnaires, par ex. `dataframe.to_dict("records")`) grâce à un
`CampusColumnMapping`. Les noms de colonnes par défaut sont des PLACEHOLDERS non
vérifiés : à adapter aux colonnes réelles du référentiel d'UMaBot.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Protocol, Sequence

from .utils import normaliser_texte


class CampusReferentialError(Exception):
    """Référentiel des campus illisible ou incohérent avec le mapping."""


@dataclass(frozen=True)
class CampusInfo:
    campus_id: str
    nom: str
    ville: str
    operationnel: bool
    statut: str = ""                      # statut brut du référentiel (traçabilité)
    etablissements: tuple[str, ...] = ()  # codes : ENS, ENSPM, FALSH, FS, FSEG, FSJP, ENSMIP


class CampusProvider(Protocol):
    """Contrat minimal attendu du référentiel des campus."""

    def get_campus(self, campus_id: str) -> CampusInfo | None: ...

    def campuses_of_etablissement(self, code_etablissement: str) -> Sequence[CampusInfo]: ...


class InMemoryCampusProvider:
    """Implémentation simple sur liste de CampusInfo (tests, exemples)."""

    def __init__(self, campus: Iterable[CampusInfo]) -> None:
        self._campus = {c.campus_id: c for c in campus}

    def get_campus(self, campus_id: str) -> CampusInfo | None:
        return self._campus.get(campus_id)

    def campuses_of_etablissement(self, code_etablissement: str) -> list[CampusInfo]:
        code = normaliser_texte(code_etablissement)
        return [
            c for c in self._campus.values()
            if code in {normaliser_texte(e) for e in c.etablissements}
        ]


@dataclass(frozen=True)
class CampusColumnMapping:
    """Correspondance entre les colonnes du référentiel existant et le module.

    ATTENTION : valeurs par défaut = hypothèses NON vérifiées.
    """

    campus_id: str = "campus_id"
    nom: str = "campus"
    ville: str = "ville"
    statut: str = "statut_operationnel"
    etablissements: str | None = "etablissements"  # None si la colonne n'existe pas
    separateur_etablissements: str = ";"
    valeurs_operationnelles: tuple[str, ...] = ("operationnel",)


def _norm_statut(valeur: object) -> str:
    return normaliser_texte(str(valeur or "")).replace("-", "_").replace(" ", "_")


class ReferentielCampusAdapter(InMemoryCampusProvider):
    """Adapte des enregistrements du référentiel existant au contrat CampusProvider."""

    @classmethod
    def from_records(
        cls, records: Iterable[Mapping[str, object]], mapping: CampusColumnMapping | None = None
    ) -> "ReferentielCampusAdapter":
        m = mapping or CampusColumnMapping()
        ok = {_norm_statut(v) for v in m.valeurs_operationnelles}
        campus: list[CampusInfo] = []
        for i, rec in enumerate(records, start=1):
            requis = [m.campus_id, m.nom, m.ville, m.statut]
            absents = [c for c in requis if c not in rec]
            if absents:
                raise CampusReferentialError(
                    f"Colonnes absentes de l'enregistrement {i} : {', '.join(absents)}. "
                    f"Colonnes disponibles : {', '.join(map(str, rec))}. "
                    "Adaptez CampusColumnMapping."
                )
            statut_brut = str(rec[m.statut] or "").strip()
            etabs: tuple[str, ...] = ()
            if m.etablissements and rec.get(m.etablissements):
                etabs = tuple(
                    p.strip() for p in str(rec[m.etablissements]).split(m.separateur_etablissements)
                    if p.strip()
                )
            campus.append(
                CampusInfo(
                    campus_id=str(rec[m.campus_id]).strip(),
                    nom=str(rec[m.nom]).strip(),
                    ville=str(rec[m.ville]).strip(),
                    # Prudence : tout statut inconnu ou vide = NON opérationnel.
                    operationnel=_norm_statut(statut_brut) in ok,
                    statut=statut_brut,
                    etablissements=etabs,
                )
            )
        return cls(campus)

    @classmethod
    def from_csv(
        cls, chemin: str | Path, mapping: CampusColumnMapping | None = None,
        *, delimiter: str = ",", encoding: str = "utf-8-sig",
    ) -> "ReferentielCampusAdapter":
        chemin = Path(chemin)
        if not chemin.is_file():
            raise CampusReferentialError(f"Référentiel des campus introuvable : {chemin}")
        try:
            with chemin.open(newline="", encoding=encoding) as f:
                records = list(csv.DictReader(f, delimiter=delimiter))
        except (OSError, UnicodeDecodeError, csv.Error) as exc:
            raise CampusReferentialError(f"Lecture impossible de {chemin} : {exc}") from exc
        return cls.from_records(records, mapping)
