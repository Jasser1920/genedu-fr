# 🎓 GenEdu - Guide d'utilisation des tests

## Structure du projet

```
GenEdu/
├── requirements.txt              ← À la racine
├── Backend/
│   ├── ai_engine.py              ← Moteur LLM (amélioré)
│   ├── app.py                      ← API FastAPI (nouvelles routes)
│   ├── evaluate.py                 ← Évaluation quiz (inchangé)
│   ├── pdf_engine.py               ← PDF (inchangé)
│   ├── rag.py                      ← RAG (amélioré avec citations)
│   ├── reference_engine.py         ← NOUVEAU: Gold standard
│   ├── metrics_engine.py           ← NOUVEAU: BLEU, ROUGE, BERTScore
│   ├── experiment_pipeline.py      ← NOUVEAU: Pipeline publication
│   ├── test_genedu.py              ← Test complet (ce fichier)
│   └── quick_test.py               ← Test rapide 30s
└── Frontend/
    └── app.html                    ← Interface (inchangée)
```

## Installation

```bash
# 1. Aller à la racine du projet
cd GenEdu

# 2. Créer environnement virtuel (recommandé)
python -m venv venv

# Activer (Mac/Linux)
source venv/bin/activate

# Activer (Windows)
venv\Scripts\activate

# 3. Installer les dépendances
pip install -r requirements.txt

# 4. Vérifier l'installation
python -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True)"
```

## Tests

### Test rapide (30 secondes)
```bash
cd Backend
python quick_test.py
```
Vérifie les imports et calcule les métriques sur un exemple simple.

### Test complet (2-5 minutes)
```bash
cd Backend
python test_genedu.py
```
Vérifie:
1. ✅ Tous les modules installés
2. ✅ Tous les fichiers présents
3. ✅ Métriques BLEU, ROUGE, BERTScore
4. ✅ Pipeline avec LLM (optionnel)
5. ✅ Routes API

## Lancer le serveur

```bash
cd Backend
uvicorn app:app --reload
```

Le serveur démarre sur `http://127.0.0.1:8000`

## Nouvelles routes API

### 1. Évaluation automatique d'une question
```bash
curl -X POST "http://127.0.0.1:8000/evaluate-automatic" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is machine learning?",
    "level": "beginner",
    "topic": "machine learning",
    "use_rag": true
  }'
```

**Réponse:**
```json
{
  "status": "success",
  "question": "What is machine learning?",
  "assistant_answer": "...",
  "reference_answer": "...",
  "metrics": {
    "bleu": 0.2345,
    "rouge": { "rouge1_f1": 0.4567, ... },
    "bertscore": { "f1": 0.8765, ... },
    "rag_faithfulness": 0.85,
    "rag_hallucination_rate": 0.15
  }
}
```

### 2. Lancer l'expérience complète (30-50 questions)
```bash
curl -X POST "http://127.0.0.1:8000/run-experiment"
```

Génère:
- `generation_results.csv` - Toutes les réponses
- `evaluation_results.csv` - Toutes les métriques
- `experiment_report.json` - Rapport d'analyse

### 3. Consulter le rapport
```bash
curl "http://127.0.0.1:8000/experiment-report"
```

## Interprétation des métriques

| Métrique | Interprétation | Seuil excellent |
|----------|---------------|-----------------|
| **BERTScore F1** | Similarité sémantique (PLUS IMPORTANT) | > 0.85 |
| **Faithfulness** | Fidélité au contexte RAG | > 0.80 |
| **Hallucination** | Taux d'information hors contexte | < 0.20 |
| ROUGE-L F1 | Similarité structurelle | > 0.70 |
| BLEU | Recouvrement lexical strict | > 0.30 |

## Personnalisation

### Modifier le dataset de test
Éditez `experiment_pipeline.py` et modifiez `TEST_DATASET`:

```python
TEST_DATASET = [
    {"id": 1, "question": "Votre question?", "topic": "sujet", "level": "beginner"},
    # Ajoutez 30-50 questions...
]
```

### Comparer avec/sans RAG
Dans `experiment_pipeline.py`, changez:
```python
results_df = run_generation_pipeline(TEST_DATASET, use_rag=True)   # Avec RAG
results_df = run_generation_pipeline(TEST_DATASET, use_rag=False)  # Sans RAG
```

## Dépannage

| Problème | Solution |
|----------|----------|
| `bert-score` lent | Normal, télécharge modèles BERT (~400MB) |
| Erreur `punkt_tab` | `python -c "import nltk; nltk.download('punkt_tab')"` |
| Erreur API Groq | Vérifiez votre clé API dans `ai_engine.py` et `reference_engine.py` |
| Fichiers RAG manquants | Vérifiez que `artifacts/` contient `items.pkl`, `faiss.index`, etc. |

## Support

Pour toute question, consultez votre encadrante ou référez-vous au fichier d'évaluation technique fourni.
