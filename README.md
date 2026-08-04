# IDS ML — Module de Classification pour SOC

Système de détection d'intrusion basé sur Machine Learning, conçu pour s'intégrer
à une architecture SOC existante (pfSense → Snort IDS → ELK Stack → n8n SOAR).

## Architecture

```
pfSense → Snort IDS → Logstash → Elasticsearch 7.17
                                        ↓
                              API ML (FastAPI :8000)
                                        ↓
                              n8n SOAR (webhook)
                                  ↓           ↓
                           VirusTotal       MISP
                                  ↓
                           Score de risque
```

Le module ML s'insère **avant** le scoring de risque dans n8n pour :
- Filtrer les faux positifs (réduction du bruit d'alertes)
- Scorer chaque alerte avec une probabilité de vrai positif
- Prioriser le traitement humain sur les alertes à haute confiance

## État Actuel

Le projet implémente désormais deux pipelines distincts pour garantir la rigueur académique et la viabilité en production :

### 1. Modèle Académique (NSL-KDD Benchmark)
Ce modèle est utilisé pour la validation scientifique. Il utilise les 41 features officielles de NSL-KDD et respecte strictement la séparation Train/Test.

**Performances du modèle (Random Forest sur `KDDTest+`) :**
- **Accuracy globale** : 74.68%
- **Détection des classes** :
  - **DoS** : F1 = 86.9%
  - **Normal** : F1 = 77.5%
  - **Probe** : F1 = 70.3%
  - **R2L** : F1 = 0.9% (Classe difficile / concept drift)
  - **U2R** : F1 = 2.8% (Classe rare)

Ces résultats reflètent le niveau de difficulté réel du dataset NSL-KDD lorsque le modèle fait face à des attaques inédites dans le Test set. Le modèle est sauvegardé sous `models/nsl_kdd_benchmark.joblib`.

### 2. Modèle de Production (Snort/n8n)
Ce modèle (14 features réseau et temporelles) est conçu pour s'exécuter en temps réel dans le SOC. Il doit être entraîné sur vos propres logs annotés depuis Elasticsearch. Il est sauvegardé sous `models/production_snort_model.joblib`. L'API FastAPI charge ce modèle par défaut.

## Installation

### Prérequis
- Python 3.9+
- Elasticsearch 7.17.x accessible
- n8n configuré avec webhook Snort

### Installation des dépendances

```bash
cd /chemin/vers/snor
pip install -r requirements.txt

# Optionnel : installer XGBoost pour de meilleures performances
pip install xgboost>=1.7.0
```

## Utilisation

### 1. Benchmark Académique (Validation scientifique)

Pour reproduire les résultats sur NSL-KDD (nécessite `KDDTrain+.txt` et `KDDTest+.txt` dans le dossier `data/`) :

```bash
python -m src.training_benchmark
```
Le modèle d'évaluation est sauvegardé sous `models/nsl_kdd_benchmark.joblib`.

### 2. Entraînement de Production (SOC)

Pour entraîner le modèle de production sur vos propres données Snort (doivent contenir 14 features + label) :

```bash
# Exemple sur des données préalablement extraites d'ES
python -m src.training --dataset data/mes_logs_annotes.csv --type custom
```
Le modèle de production est sauvegardé sous `models/production_snort_model.joblib`.

### 2. Extraction de features depuis Elasticsearch

```bash
# Extraire les 7 derniers jours
python -m src.feature_extraction --jours 7 --sortie data/features_extraites.csv
```

### 3. Lancement de l'API

```bash
# Production
uvicorn src.api:app --host 0.0.0.0 --port 8000

# Développement (rechargement automatique)
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```

L'API est accessible sur `http://localhost:8000` avec documentation
Swagger sur `/docs`.

### 4. Test de l'API

```bash
# Health check
curl http://localhost:8000/health

# Prédiction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "src_ip": "192.168.1.105",
    "dest_ip": "203.0.113.50",
    "src_port": 54321,
    "dest_port": 443,
    "protocol": "TCP",
    "signature_id": "1:2024897:1",
    "signature_msg": "ET SCAN Potential SSH Scan",
    "priority": 2,
    "packet_size": 1460
  }'

# Réentraînement (protégé par clé API)
curl -X POST "http://localhost:8000/retrain?derniers_jours=30" \
  -H "X-API-Key: changeme-ids-ml-secret-key"
```

### 5. Intégration n8n

Voir `n8n/n8n_http_request.json` pour l'exemple complet de nœud HTTP Request.

Dans votre workflow n8n :
1. Après le webhook Snort, ajoutez un nœud **HTTP Request** vers `POST /predict`
2. Mappez les champs de l'alerte vers le body JSON attendu
3. Utilisez un nœud **Switch** pour router selon `classification` :
   - `true_positive` + confiance `high` → enrichissement VirusTotal/MISP
   - `true_positive` + confiance `medium` → file d'attente de revue
   - `false_positive` → log et suppression

## Structure du projet

```
snor/
├── config/
│   └── config.yaml              # Configuration centralisée
├── src/
│   ├── __init__.py
│   ├── feature_extraction.py    # Extraction features depuis ES
│   ├── preprocessing.py         # Pipeline préprocessing scikit-learn
│   ├── training.py              # Entraînement et réentraînement
│   └── api.py                   # API FastAPI
├── models/                      # Modèles sérialisés (.joblib)
├── data/                        # Datasets
├── n8n/
│   └── n8n_http_request.json    # Exemple intégration n8n
├── requirements.txt
└── README.md
```

## Configuration

Toute la configuration est centralisée dans `config/config.yaml` :

- **elasticsearch** : Connexion, index pattern, scroll
- **field_mapping** : Mapping des champs Snort dans ES
- **model** : Algorithme, hyperparamètres
- **api** : Port, clé API, seuils de confiance
- **retrain** : Fenêtre de réentraînement

## Réentraînement périodique

### Via cron (recommandé)

```bash
# Réentraînement chaque dimanche à 2h du matin
0 2 * * 0 cd /chemin/vers/snor && python -c "
from src.training import EntraneurModele
e = EntraneurModele('config/config.yaml')
e.reentrainer(derniers_jours=30)
"
```

### Via l'API

```bash
curl -X POST "http://localhost:8000/retrain?derniers_jours=30" \
  -H "X-API-Key: changeme-ids-ml-secret-key"
```

### Via n8n (Schedule Trigger)

Configurez un nœud Schedule Trigger dans n8n pour appeler `/retrain`
périodiquement.

## Sécurité

> ⚠️ **En production, assurez-vous de** :
> - Changer la clé API dans `config.yaml`
> - Activer HTTPS (reverse proxy nginx)
> - Restreindre l'accès réseau à l'API (firewall)
> - Activer l'authentification ES si ce n'est pas déjà fait

## Licence

Usage interne SOC.
