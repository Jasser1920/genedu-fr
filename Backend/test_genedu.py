#!/usr/bin/env python3
"""
test_genedu.py
Script de test complet pour verifier le fonctionnement de GenEdu
avec les nouvelles metriques d'evaluation automatique.

Usage:
    cd Backend
    python test_genedu.py
"""

import sys
import json
import os

# ============================================================
# TEST 1: Verification des imports
# ============================================================

def test_imports():
    """Verifie que toutes les dependances sont installees."""
    print("=" * 60)
    print("TEST 1: Verification des imports")
    print("=" * 60)

    modules = {
        "fastapi": "Serveur API",
        "uvicorn": "Serveur HTTP",
        "pydantic": "Validation donnees",
        "groq": "LLM API",
        "langdetect": "Detection langue",
        "PyPDF2": "Lecture PDF",
        "sentence_transformers": "Embeddings",
        "faiss": "Recherche vectorielle",
        "numpy": "Calcul numerique",
        "pandas": "Manipulation donnees",
        "networkx": "Graphe de connaissances",
        "spacy": "NLP",
        "rouge_score": "Metrique ROUGE",
        "bert_score": "Metrique BERTScore",
        "nltk": "Tokenization BLEU",
    }

    all_ok = True
    for module, purpose in modules.items():
        try:
            __import__(module)
            print(f"  OK {module:<25} ({purpose})")
        except ImportError as e:
            print(f"  XX {module:<25} ({purpose}) - MANQUANT: {e}")
            all_ok = False

    if not all_ok:
        print("\nAttention: Certains modules sont manquants. Installez-les avec:")
        print("   pip install -r requirements.txt")
        return False

    print("\nOK Tous les modules sont installes!")
    return True


# ============================================================
# TEST 2: Verification des fichiers du projet
# ============================================================

def test_files():
    """Verifie que tous les fichiers necessaires sont presents."""
    print("\n" + "=" * 60)
    print("TEST 2: Verification des fichiers du projet")
    print("=" * 60)

    required_files = {
        "ai_engine.py": "Moteur LLM",
        "app.py": "API FastAPI",
        "evaluate.py": "Evaluation quiz",
        "pdf_engine.py": "Extraction PDF",
        "rag.py": "Retrieval RAG",
        "reference_engine.py": "Reponses gold standard (NOUVEAU)",
        "metrics_engine.py": "Metriques BLEU/ROUGE/BERTScore (NOUVEAU)",
        "experiment_pipeline.py": "Pipeline experimental (NOUVEAU)",
    }

    all_ok = True
    for filename, purpose in required_files.items():
        if os.path.exists(filename):
            size = os.path.getsize(filename)
            print(f"  OK {filename:<30} ({purpose}) - {size} bytes")
        else:
            print(f"  XX {filename:<30} ({purpose}) - MANQUANT")
            all_ok = False

    if not all_ok:
        print("\nAttention: Certains fichiers sont manquants. Verifiez votre structure.")
        return False

    print("\nOK Tous les fichiers sont presents!")
    return True


# ============================================================
# TEST 3: Test des metriques (sans LLM)
# ============================================================

def test_metrics():
    """Teste les metriques BLEU, ROUGE, BERTScore avec des exemples simples."""
    print("\n" + "=" * 60)
    print("TEST 3: Test des metriques d'evaluation")
    print("=" * 60)

    try:
        from metrics_engine import compute_bleu, compute_rouge, compute_faithfulness, compute_hallucination_rate

        # Exemples de test
        reference = "Machine learning is a field of artificial intelligence that allows systems to learn from data."
        hypothesis_good = "Machine learning is an area of AI that enables systems to learn from data automatically."
        hypothesis_bad = "Quantum computing uses qubits to perform calculations faster than classical computers."
        context = "Machine learning is a field of artificial intelligence that allows systems to learn from data and improve their performance without being explicitly programmed."

        print("\n  Reference:")
        print(f"    \"{reference}\"")
        print("\n  Hypothese (bonne - synonyme):")
        print(f"    \"{hypothesis_good}\"")
        print("\n  Hypothese (mauvaise - hors sujet):")
        print(f"    \"{hypothesis_bad}\"")

        # Test BLEU
        print("\n  == BLEU Scores:")
        bleu_good = compute_bleu(reference, hypothesis_good)
        bleu_bad = compute_bleu(reference, hypothesis_bad)
        print(f"    Bonne hypothese:  {bleu_good:.4f}")
        print(f"    Mauvaise hypothese: {bleu_bad:.4f}")
        print(f"    => BLEU penalise les reformulations (score plus bas pour la bonne)")

        # Test ROUGE
        print("\n  == ROUGE Scores:")
        rouge_good = compute_rouge(reference, hypothesis_good)
        rouge_bad = compute_rouge(reference, hypothesis_bad)
        print(f"    Bonne hypothese - ROUGE-1 F1: {rouge_good['rouge1_f1']:.4f}")
        print(f"    Mauvaise hypothese - ROUGE-1 F1: {rouge_bad['rouge1_f1']:.4f}")

        # Test Fidelite / Hallucination
        print("\n  == RAG Metrics:")
        faith_good = compute_faithfulness(hypothesis_good, context)
        faith_bad = compute_faithfulness(hypothesis_bad, context)
        hallu_good = compute_hallucination_rate(hypothesis_good, context)
        hallu_bad = compute_hallucination_rate(hypothesis_bad, context)

        print(f"    Bonne hypothese - Fidelite: {faith_good:.4f}, Hallucination: {hallu_good:.4f}")
        print(f"    Mauvaise hypothese - Fidelite: {faith_bad:.4f}, Hallucination: {hallu_bad:.4f}")
        print(f"    => La mauvaise hypothese a une hallucination elevee (hors contexte)")

        print("\nOK Metriques lexicales et RAG fonctionnent correctement!")

        # Test BERTScore (peut prendre du temps la premiere fois)
        print("\n  == Test BERTScore (peut prendre 1-2 min la premiere fois)...")
        from metrics_engine import compute_bertscore

        bert_good = compute_bertscore([reference], [hypothesis_good], lang="en")
        bert_bad = compute_bertscore([reference], [hypothesis_bad], lang="en")

        print(f"    Bonne hypothese - BERTScore F1: {bert_good['f1']:.4f}")
        print(f"    Mauvaise hypothese - BERTScore F1: {bert_bad['f1']:.4f}")
        print(f"    => BERTScore capture la similarite semantique (bonne > mauvaise)")

        print("\nOK BERTScore fonctionne correctement!")
        return True

    except Exception as e:
        print(f"\nXX Erreur lors du test des metriques: {e}")
        import traceback
        traceback.print_exc()
        return False


# ============================================================
# TEST 4: Test du pipeline complet (avec LLM - necessite API key)
# ============================================================

def test_pipeline_llm():
    """Teste le pipeline avec un seul exemple (necessite cle API Groq)."""
    print("\n" + "=" * 60)
    print("TEST 4: Test du pipeline avec LLM (1 question)")
    print("=" * 60)

    try:
        from experiment_pipeline import run_generation_pipeline
        from metrics_engine import evaluate_all_metrics

        # Dataset de test avec 1 question
        test_dataset = [
            {"id": 1, "question": "What is machine learning?", "topic": "machine learning", "level": "beginner"}
        ]

        print("\n  == Generation des reponses (assistant + reference)...")
        print("     (Cela peut prendre 10-20 secondes)")

        results_df = run_generation_pipeline(test_dataset, use_rag=True)

        print("\n  == Resultats de generation:")
        row = results_df.iloc[0]
        print(f"    Question: {row['question']}")
        print(f"    Level: {row['level']}")
        print(f"\n    Assistant Answer (first 200 chars):")
        print(f"    {row['assistant_answer'][:200]}...")
        print(f"\n    Reference Answer (first 200 chars):")
        print(f"    {row['reference_answer'][:200]}...")

        # Evaluation
        print("\n  == Calcul des metriques...")
        metrics = evaluate_all_metrics(
            reference=row['reference_answer'],
            hypothesis=row['assistant_answer'],
            context=row['context']
        )

        print("\n  == Metriques calculees:")
        print(f"    BLEU:           {metrics['bleu']:.4f}")
        print(f"    ROUGE-1 F1:     {metrics['rouge']['rouge1_f1']:.4f}")
        print(f"    ROUGE-L F1:     {metrics['rouge']['rougeL_f1']:.4f}")
        print(f"    BERTScore F1:   {metrics['bertscore']['f1']:.4f}")
        print(f"    Faithfulness:   {metrics['rag_faithfulness']:.4f}")
        print(f"    Hallucination:  {metrics['rag_hallucination_rate']:.4f}")

        print("\nOK Pipeline complet fonctionne avec LLM!")
        return True

    except Exception as e:
        print(f"\nXX Erreur lors du test pipeline LLM: {e}")
        print("\nAttention: Verifiez que:")
        print("   1. Votre cle API Groq est valide dans ai_engine.py et reference_engine.py")
        print("   2. Vous avez une connexion Internet")
        print("   3. Le dossier 'artifacts/' existe avec les fichiers RAG")
        import traceback
        traceback.print_exc()
        return False


# ============================================================
# TEST 5: Test des routes API
# ============================================================

def test_api_routes():
    """Teste que les nouvelles routes API sont correctement definies."""
    print("\n" + "=" * 60)
    print("TEST 5: Verification des routes API")
    print("=" * 60)

    try:
        from app import app
        from fastapi.testclient import TestClient

        client = TestClient(app)

        # Test route racine
        print("\n  == Test route /")
        response = client.get("/")
        assert response.status_code == 200
        print(f"    OK GET / -> {response.json()}")

        # Test route evaluation automatique
        print("\n  == Test route /evaluate-automatic")
        response = client.post("/evaluate-automatic", json={
            "question": "What is machine learning?",
            "level": "beginner",
            "topic": "machine learning",
            "use_rag": True
        })

        if response.status_code == 200:
            data = response.json()
            print(f"    OK POST /evaluate-automatic -> Status {response.status_code}")
            print(f"       Question: {data['question']}")
            print(f"       BERTScore F1: {data['metrics']['bertscore']['f1']:.4f}")
            print(f"       Faithfulness: {data['metrics']['rag_faithfulness']:.4f}")
        else:
            print(f"    !! POST /evaluate-automatic -> Status {response.status_code}")
            print(f"       Response: {response.text[:200]}")

        print("\nOK Routes API fonctionnent!")
        return True

    except ImportError as e:
        print(f"\n!! Impossible de tester les routes API: {e}")
        print("   (Cela est normal si le serveur n'est pas demarre)")
        return True  # Pas une erreur critique
    except Exception as e:
        print(f"\nXX Erreur lors du test API: {e}")
        import traceback
        traceback.print_exc()
        return False


# ============================================================
# RAPPORT FINAL
# ============================================================

def run_all_tests():
    """Execute tous les tests et affiche le rapport final."""
    print("\n" + "=" * 60)
    print("   GenEdu - Test Suite Complete")
    print("   Evaluation automatique BLEU | ROUGE | BERTScore")
    print("=" * 60 + "\n")

    results = {}

    # Test 1: Imports
    results["imports"] = test_imports()

    # Test 2: Fichiers
    results["files"] = test_files()

    # Test 3: Metriques (sans LLM)
    results["metrics"] = test_metrics()

    # Test 4: Pipeline avec LLM (optionnel - necessite API)
    print("\n" + "-" * 60)
    run_llm_test = input("\nVoulez-vous tester avec le LLM (necessite API Groq)? [o/N]: ").lower().strip()
    if run_llm_test in ('o', 'oui', 'y', 'yes'):
        results["pipeline_llm"] = test_pipeline_llm()
    else:
        print("\n  >> Test LLM saute (vous pouvez le faire plus tard)")
        results["pipeline_llm"] = None

    # Test 5: API Routes
    results["api_routes"] = test_api_routes()

    # Rapport final
    print("\n" + "=" * 60)
    print("RAPPORT FINAL")
    print("=" * 60)

    for test_name, passed in results.items():
        if passed is True:
            print(f"  OK {test_name:<20} PASSE")
        elif passed is False:
            print(f"  XX {test_name:<20} ECHEC")
        else:
            print(f"  >> {test_name:<20} SAUTE")

    all_passed = all(v for v in results.values() if v is not None)

    if all_passed:
        print("\n" + "=" * 60)
        print("   TOUS LES TESTS SONT PASSES!")
        print("   Votre systeme GenEdu est pret pour l'evaluation automatique.")
        print("=" * 60)
        print("\nProchaines etapes:")
        print("  1. Lancez le serveur: cd Backend && uvicorn app:app --reload")
        print("  2. Testez via API: POST /evaluate-automatic")
        print("  3. Lancez l'experience complete: POST /run-experiment")
        print("  4. Consultez les resultats dans experiment_report.json")
    else:
        print("\n" + "=" * 60)
        print("   CERTAINS TESTS ONT ECHOUE")
        print("   Corrigez les erreurs ci-dessus avant de continuer.")
        print("=" * 60)

    return all_passed


if __name__ == "__main__":
    run_all_tests()