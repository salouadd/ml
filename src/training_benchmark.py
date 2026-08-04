"""
=============================================================================
 Module de Benchmark Académique — NSL-KDD
=============================================================================

 Ce script entraîne et évalue de manière rigoureuse un modèle Random Forest
 sur le dataset NSL-KDD, en respectant la séparation stricte Train/Test.

 Méthodologie :
 - Entraînement sur KDDTrain+.txt (jamais sur KDDTest+)
 - Évaluation sur KDDTest+.txt (jamais vu pendant l'entraînement)
 - Utilisation des 41 features officielles de NSL-KDD
 - Mapping des labels spécifiques vers les 5 macro-classes :
   Normal, DoS, Probe, R2L, U2R
 - Affichage du rapport de classification par classe et de la matrice
   de confusion pour repérer les erreurs (ex: classes rares).

 Sortie :
 - models/nsl_kdd_benchmark.joblib
=============================================================================
"""

import logging
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# --- Configuration du logger ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("ids_ml.benchmark")

# --- Définition des 41 colonnes officielles NSL-KDD + label + difficulty ---
COLONNES_NSL_KDD = [
    "duration", "protocol_type", "service", "flag", "src_bytes",
    "dst_bytes", "land", "wrong_fragment", "urgent", "hot",
    "num_failed_logins", "logged_in", "num_compromised", "root_shell",
    "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty_level"
]

FEATURES_CATEGORIELLES = ["protocol_type", "service", "flag"]
# Les 38 autres features sont numériques ou booléennes
FEATURES_NUMERIQUES = [c for c in COLONNES_NSL_KDD if c not in FEATURES_CATEGORIELLES and c not in ["label", "difficulty_level"]]

# --- Mapping des attaques vers les 5 macro-classes académiques ---
MAPPING_CLASSES = {
    "normal": "Normal",
    
    # DoS (Denial of Service)
    "neptune": "DoS", "smurf": "DoS", "pod": "DoS", "teardrop": "DoS",
    "land": "DoS", "back": "DoS", "apache2": "DoS", "udpstorm": "DoS",
    "processtable": "DoS", "worm": "DoS", "mailbomb": "DoS",
    
    # Probe (Surveillance / Scan)
    "satan": "Probe", "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe",
    "mscan": "Probe", "saint": "Probe",
    
    # R2L (Remote to Local)
    "guess_passwd": "R2L", "ftp_write": "R2L", "imap": "R2L", "phf": "R2L",
    "multihop": "R2L", "warezmaster": "R2L", "warezclient": "R2L",
    "spy": "R2L", "xlock": "R2L", "xsnoop": "R2L", "snmpguess": "R2L",
    "snmpgetattack": "R2L", "httptunnel": "R2L", "sendmail": "R2L", "named": "R2L",
    
    # U2R (User to Root)
    "buffer_overflow": "U2R", "loadmodule": "U2R", "rootkit": "U2R",
    "perl": "U2R", "sqlattack": "U2R", "xterm": "U2R", "ps": "U2R"
}

def charger_dataset(chemin: str) -> pd.DataFrame:
    """Charge le CSV NSL-KDD avec les noms de colonnes officiels et applique le mapping."""
    logger.info("Chargement de %s...", chemin)
    df = pd.read_csv(chemin, header=None, names=COLONNES_NSL_KDD)
    
    # Supprimer la difficulté (inutile pour la classification)
    if "difficulty_level" in df.columns:
        df = df.drop(columns=["difficulty_level"])
        
    # Mapper les labels spécifiques vers les 5 macro-classes
    df["label"] = df["label"].str.strip().map(MAPPING_CLASSES)
    
    # S'il reste des attaques inconnues, on les classe dans "Unknown" ou "Normal"
    df["label"] = df["label"].fillna("Normal")
    
    logger.info("Dataset chargé — %d lignes", len(df))
    return df

def construire_pipeline() -> Pipeline:
    """Construit le pipeline scikit-learn (Preprocessing + Classifier)."""
    
    # Encodage OneHot pour les variables textuelles (protocol, service, flag)
    # handle_unknown="ignore" permet de gérer les services qui apparaîtraient
    # dans le Test set mais pas dans le Train set.
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), FEATURES_NUMERIQUES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), FEATURES_CATEGORIELLES)
        ]
    )
    
    # Random Forest avec des paramètres robustes
    classifier = RandomForestClassifier(
        n_estimators=100,
        max_depth=None,
        class_weight="balanced", # Important car U2R et R2L sont rares
        random_state=42,
        n_jobs=-1
    )
    
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])
    
    return pipeline

def main():
    chemin_train = "data/KDDTrain+.txt"
    chemin_test = "data/KDDTest+.txt"
    
    if not Path(chemin_train).exists() or not Path(chemin_test).exists():
        logger.error(f"Fichiers manquants. Veuillez placer {chemin_train} et {chemin_test} dans le dossier data/")
        return
        
    # 1. Chargement rigoureux et séparé
    df_train = charger_dataset(chemin_train)
    df_test = charger_dataset(chemin_test)
    
    X_train = df_train.drop(columns=["label"])
    y_train = df_train["label"]
    
    X_test = df_test.drop(columns=["label"])
    y_test = df_test["label"]
    
    # 2. Construction et Entraînement du pipeline
    logger.info("Début de l'entraînement du modèle sur KDDTrain+...")
    pipeline = construire_pipeline()
    
    # Le pipeline s'assure que le scaler et le OneHotEncoder sont fittés
    # uniquement sur X_train, évitant tout data leakage.
    pipeline.fit(X_train, y_train)
    logger.info("Entraînement terminé.")
    
    # 3. Évaluation sur KDDTest+ (données jamais vues)
    logger.info("Évaluation du modèle sur KDDTest+...")
    y_pred = pipeline.predict(X_test)
    
    # 4. Affichage des résultats
    print("\n" + "="*60)
    print("RAPPORT DE CLASSIFICATION (Test Set KDDTest+)")
    print("="*60)
    print(classification_report(y_test, y_pred, digits=4))
    
    print("\n" + "="*60)
    print("MATRICE DE CONFUSION")
    print("Lignes: Réalité (Normal, DoS, Probe, R2L, U2R)")
    print("Colonnes: Prédictions")
    print("="*60)
    
    labels_ordre = ["Normal", "DoS", "Probe", "R2L", "U2R"]
    cm = confusion_matrix(y_test, y_pred, labels=labels_ordre)
    df_cm = pd.DataFrame(cm, index=labels_ordre, columns=labels_ordre)
    print(df_cm)
    
    # 5. Sauvegarde du modèle
    dossier_models = Path("models")
    dossier_models.mkdir(exist_ok=True)
    chemin_sauvegarde = dossier_models / "nsl_kdd_benchmark.joblib"
    joblib.dump(pipeline, chemin_sauvegarde)
    logger.info(f"\nModèle benchmark sauvegardé dans : {chemin_sauvegarde}")

if __name__ == "__main__":
    main()
