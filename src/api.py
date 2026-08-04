"""
=============================================================================
 API FastAPI — Système IDS ML pour SOC
=============================================================================

 API REST légère exposant le modèle de classification IDS ML.

 Endpoints :
   POST /predict   — Classification d'une alerte Snort
   GET  /health    — État du modèle et du service
   POST /retrain   — Déclenchement du réentraînement (protégé par clé API)

 Intégration :
   Appelée par n8n (nœud HTTP Request) dans le workflow SOAR.
   S'insère entre la réception de l'alerte et l'enrichissement
   VirusTotal/MISP pour filtrer les faux positifs.

 Lancement :
   uvicorn src.api:app --host 0.0.0.0 --port 8000
   # Ou avec rechargement automatique (dev) :
   uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
=============================================================================
"""

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
from fastapi import FastAPI, Header, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field

from src.feature_extraction import SnortFeatureExtractor, charger_config
from src.preprocessing import PipelinePreprocessing

# --- Configuration du logger ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("ids_ml.api")

# --- Chargement de la configuration ---
CONFIG_PATH = "config/config.yaml"
config = charger_config(CONFIG_PATH)

# =============================================================================
# Schémas Pydantic (validation des entrées/sorties)
# =============================================================================


class AlerteSnort(BaseModel):
    """
    Schéma d'une alerte Snort en entrée de /predict.

    Tous les champs correspondent aux features brutes extraites
    d'une alerte Snort (via Elasticsearch ou directement depuis n8n).
    """

    src_ip: str = Field(..., description="Adresse IP source", examples=["192.168.1.100"])
    dest_ip: str = Field(..., description="Adresse IP destination", examples=["10.0.0.1"])
    src_port: int = Field(0, description="Port source", examples=[54321])
    dest_port: int = Field(0, description="Port destination", examples=[443])
    protocol: str = Field("TCP", description="Protocole (TCP, UDP, ICMP)", examples=["TCP"])
    signature_id: str = Field(
        "unknown", description="SID de la signature Snort", examples=["1:2024897:1"]
    )
    signature_msg: str = Field(
        "", description="Message de la signature Snort",
        examples=["ET SCAN Potential SSH Scan"],
    )
    priority: int = Field(3, ge=1, le=4, description="Priorité Snort (1=haute, 4=basse)")
    packet_size: int = Field(0, ge=0, description="Taille du paquet en octets")
    timestamp: Optional[str] = Field(
        None,
        description="Horodatage ISO 8601 de l'alerte",
        examples=["2024-01-15T14:30:00Z"],
    )


class ResultatPrediction(BaseModel):
    """
    Schéma de la réponse de /predict.

    Fournit la classification, la probabilité, et un niveau de confiance
    lisible pour faciliter le traitement dans n8n.
    """

    classification: str = Field(
        ..., description="Classification de l'alerte",
        examples=["true_positive"],
    )
    probabilite: float = Field(
        ..., description="Probabilité de la classe prédite (0.0 à 1.0)",
        examples=[0.87],
    )
    confiance: str = Field(
        ..., description="Niveau de confiance (high, medium, low)",
        examples=["high"],
    )
    details: Dict[str, Any] = Field(
        default_factory=dict,
        description="Détails supplémentaires (probabilités par classe)",
    )


class ReponseRetrain(BaseModel):
    """Schéma de la réponse de /retrain."""

    status: str
    message: str
    metriques: Optional[Dict[str, Any]] = None


class ReponseHealth(BaseModel):
    """Schéma de la réponse de /health."""

    status: str
    modele_charge: bool
    algorithme: Optional[str] = None
    date_entrainement: Optional[str] = None
    nombre_features: Optional[int] = None
    classes: Optional[list] = None


# =============================================================================
# Gestionnaire du modèle ML (singleton chargé au démarrage)
# =============================================================================


class GestionnaireModele:
    """
    Gère le chargement et l'utilisation du modèle ML.

    Charge le modèle et le pipeline au démarrage, et expose
    des méthodes pour prédire et réentraîner.

    Attributes:
        modele: Modèle ML chargé (RandomForest ou XGBoost)
        pipeline: Pipeline de préprocessing chargé
        metadata: Métadonnées du modèle (date, métriques, etc.)
        est_pret: Indique si le modèle est chargé et opérationnel
    """

    def __init__(self):
        """Initialise le gestionnaire (sans charger le modèle)."""
        self.modele = None
        self.pipeline: Optional[PipelinePreprocessing] = None
        self.metadata: Dict[str, Any] = {}
        self.est_pret: bool = False

    def charger(self) -> bool:
        """
        Charge le modèle et le pipeline depuis le disque.

        Returns:
            True si le chargement a réussi, False sinon
        """
        model_dir = Path(config["model"]["model_dir"])
        chemin_modele = model_dir / config["model"]["model_filename"]
        chemin_metadata = model_dir / "metadata.json"

        # Vérification de l'existence des fichiers
        if not chemin_modele.exists():
            logger.warning(
                "Modèle introuvable : %s — "
                "Le service démarre sans modèle. "
                "Entraînez un modèle d'abord.",
                chemin_modele,
            )
            return False

        try:
            # Chargement du modèle
            self.modele = joblib.load(chemin_modele)
            logger.info("Modèle chargé depuis %s", chemin_modele)

            # Chargement du pipeline
            self.pipeline = PipelinePreprocessing(CONFIG_PATH)
            self.pipeline.charger()
            logger.info("Pipeline de préprocessing chargé")

            # Chargement des métadonnées
            if chemin_metadata.exists():
                import json

                with open(chemin_metadata, "r", encoding="utf-8") as f:
                    self.metadata = json.load(f)

            self.est_pret = True
            logger.info("Modèle ML opérationnel ✓")
            return True

        except Exception as e:
            logger.error("Erreur au chargement du modèle : %s", e)
            self.est_pret = False
            return False

    def predire(self, alerte: AlerteSnort) -> ResultatPrediction:
        """
        Prédit la classification d'une alerte Snort.

        Séquence :
        1. Conversion de l'alerte en DataFrame
        2. Calcul des features dérivées
        3. Transformation via le pipeline
        4. Prédiction du modèle
        5. Interprétation du résultat

        Args:
            alerte: Alerte Snort à classifier

        Returns:
            Résultat de la prédiction avec classification et probabilité

        Raises:
            HTTPException: Si le modèle n'est pas chargé
        """
        if not self.est_pret:
            raise HTTPException(
                status_code=503,
                detail="Le modèle ML n'est pas chargé. "
                       "Entraînez un modèle ou vérifiez les fichiers.",
            )

        # Conversion de l'alerte en dictionnaire de features
        features_alerte = alerte.model_dump()

        # Calcul des features dérivées via l'extracteur
        extracteur = SnortFeatureExtractor.__new__(SnortFeatureExtractor)
        extracteur.config = config
        extracteur.field_map = config["field_mapping"]
        extracteur.features_config = config["features"]
        df = extracteur.extraire_features_alerte_unique(features_alerte)

        # Transformation via le pipeline de préprocessing
        X = self.pipeline.transform(df)

        # Prédiction
        prediction = self.modele.predict(X)[0]
        probabilites = self.modele.predict_proba(X)[0]

        # Interprétation
        classes = self.pipeline.label_encoder.classes_
        classe_predite = str(classes[prediction])
        proba_max = float(probabilites.max())

        # Niveau de confiance
        seuils = config["api"]["thresholds"]
        if proba_max >= seuils["high"]:
            confiance = "high"
        elif proba_max >= seuils["medium"]:
            confiance = "medium"
        else:
            confiance = "low"

        # Détails des probabilités par classe
        details = {
            str(classes[i]): round(float(p), 4)
            for i, p in enumerate(probabilites)
        }

        # Mapping des labels pour lisibilité
        # 0 → faux positif (normal), 1 → vrai positif (attaque)
        labels_lisibles = {
            "0": "false_positive",
            "1": "true_positive",
            "normal": "false_positive",
            "attack": "true_positive",
        }
        classification = labels_lisibles.get(
            classe_predite, classe_predite
        )

        return ResultatPrediction(
            classification=classification,
            probabilite=round(proba_max, 4),
            confiance=confiance,
            details=details,
        )


# =============================================================================
# Initialisation de l'application FastAPI
# =============================================================================

gestionnaire = GestionnaireModele()

app = FastAPI(
    title="IDS ML API",
    description=(
        "API de classification des alertes IDS basée sur ML. "
        "S'intègre au workflow SOC via n8n pour scorer les alertes "
        "Snort avant enrichissement VirusTotal/MISP."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)


@app.on_event("startup")
async def demarrage():
    """Charge le modèle ML au démarrage de l'API."""
    logger.info("Démarrage de l'API IDS ML...")
    gestionnaire.charger()


# =============================================================================
# Endpoints
# =============================================================================


@app.post(
    "/predict",
    response_model=ResultatPrediction,
    summary="Classifier une alerte Snort",
    description=(
        "Prend les features brutes d'une alerte Snort et retourne "
        "une classification (true_positive / false_positive) avec "
        "un score de probabilité et un niveau de confiance."
    ),
)
async def predire(alerte: AlerteSnort) -> ResultatPrediction:
    """
    Endpoint principal de classification.

    Appelé par n8n dans le workflow SOAR pour chaque nouvelle alerte.
    """
    logger.info(
        "Prédiction demandée — src=%s, dest=%s:%d, sig=%s",
        alerte.src_ip,
        alerte.dest_ip,
        alerte.dest_port,
        alerte.signature_id,
    )

    resultat = gestionnaire.predire(alerte)

    logger.info(
        "Résultat — %s (%.2f%%, confiance: %s)",
        resultat.classification,
        resultat.probabilite * 100,
        resultat.confiance,
    )
    return resultat


@app.get(
    "/health",
    response_model=ReponseHealth,
    summary="Vérifier l'état du service",
    description="Retourne l'état du modèle ML et les informations de version.",
)
async def health() -> ReponseHealth:
    """
    Endpoint de health check.

    Utile pour le monitoring et la vérification de disponibilité
    avant d'envoyer des requêtes de prédiction.
    """
    return ReponseHealth(
        status="ok" if gestionnaire.est_pret else "no_model",
        modele_charge=gestionnaire.est_pret,
        algorithme=gestionnaire.metadata.get("algorithme"),
        date_entrainement=gestionnaire.metadata.get("date_entrainement"),
        nombre_features=gestionnaire.metadata.get("nombre_features"),
        classes=gestionnaire.metadata.get("classes"),
    )


@app.post(
    "/retrain",
    response_model=ReponseRetrain,
    summary="Déclencher le réentraînement",
    description=(
        "Lance un réentraînement du modèle sur les données récentes "
        "d'Elasticsearch. Protégé par clé API."
    ),
)
async def retrain(
    background_tasks: BackgroundTasks,
    derniers_jours: int = 30,
    x_api_key: str = Header(..., alias="X-API-Key"),
) -> ReponseRetrain:
    """
    Endpoint de réentraînement (protégé par clé API).

    Le réentraînement est exécuté en tâche de fond pour ne pas
    bloquer l'API. Le modèle est rechargé automatiquement après.
    """
    # Vérification de la clé API
    cle_attendue = config["api"]["api_key"]
    if x_api_key != cle_attendue:
        raise HTTPException(
            status_code=403,
            detail="Clé API invalide",
        )

    logger.info(
        "Réentraînement demandé — %d derniers jours", derniers_jours
    )

    # Lancement en tâche de fond
    background_tasks.add_task(
        _executer_reentrainement, derniers_jours
    )

    return ReponseRetrain(
        status="accepted",
        message=(
            f"Réentraînement lancé en arrière-plan "
            f"(données des {derniers_jours} derniers jours). "
            f"Vérifiez /health pour le statut."
        ),
    )


async def _executer_reentrainement(derniers_jours: int) -> None:
    """
    Exécute le réentraînement en arrière-plan.

    Après un réentraînement réussi, recharge automatiquement
    le nouveau modèle dans le gestionnaire.

    Args:
        derniers_jours: Nombre de jours de données à utiliser
    """
    try:
        from src.training import EntraneurModele

        entraineur = EntraneurModele(CONFIG_PATH)
        metriques = entraineur.reentrainer(
            derniers_jours=derniers_jours,
            sauvegarder=True,
        )

        # Rechargement du nouveau modèle
        gestionnaire.charger()

        logger.info(
            "Réentraînement terminé avec succès — F1: %.4f",
            metriques.get("f1_score", 0),
        )

    except Exception as e:
        logger.error("Échec du réentraînement : %s", e, exc_info=True)


# =============================================================================
# Point d'entrée pour exécution directe
# =============================================================================
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.api:app",
        host=config["api"]["host"],
        port=config["api"]["port"],
        reload=True,  # Rechargement auto en dev
        log_level="info",
    )
