"""
experiment_pipeline.py
Pipeline expérimental complet pour l'évaluation de GenEdu.
Niveau publication : Dataset → Génération → Évaluation → Analyse
"""

import json
import pandas as pd
from datetime import datetime
from typing import List, Dict

from rag import graph_rag_retrieve
from ai_engine import generate_answer_evaluable, generate_quiz_evaluable
from reference_engine import generate_reference_answer, generate_reference_quiz
from metrics_engine import evaluate_all_metrics


# ============================================================
# ÉTAPE 1 : Dataset (30-50 questions) - À PERSONNALISER
# ============================================================

TEST_DATASET = [
    {"id": 1, "question": "What is machine learning?", "topic": "machine learning", "level": "beginner"},
    {"id": 2, "question": "Explain neural networks", "topic": "neural networks", "level": "intermediate"},
    {"id": 3, "question": "What is backpropagation?", "topic": "backpropagation", "level": "advanced"},
    {"id": 4, "question": "What is supervised learning?", "topic": "supervised learning", "level": "beginner"},
    {"id": 5, "question": "Explain gradient descent", "topic": "gradient descent", "level": "intermediate"},
    {"id": 6, "question": "What is overfitting?", "topic": "overfitting", "level": "beginner"},
    {"id": 7, "question": "Explain convolutional neural networks", "topic": "CNN", "level": "advanced"},
    {"id": 8, "question": "What is natural language processing?", "topic": "NLP", "level": "beginner"},
    {"id": 9, "question": "Explain transformer architecture", "topic": "transformers", "level": "advanced"},
    {"id": 10, "question": "What is reinforcement learning?", "topic": "reinforcement learning", "level": "intermediate"},
    # TODO: on peut Ajouter d'autres questions supplémentaires couvrant notre domaine
]


# ============================================================
# ÉTAPE 2 : Génération (Assistant + Référence)
# ============================================================

def run_generation_pipeline(dataset: List[Dict], use_rag: bool = True) -> pd.DataFrame:
    """
    Pour chaque question du dataset :
    1. Récupère contexte (RAG)
    2. Génère réponse assistant (votre système GenEdu)
    3. Génère réponse de référence (gold standard)
    4. Génère quiz assistant + quiz référence
    
    Returns:
        DataFrame avec toutes les générations
    """
    results = []
    
    total = len(dataset)
    for item in dataset:
        print(f"🔄 Processing {item['id']}/{total}: {item['question']}")
        
        # Récupération contexte RAG
        context_docs = graph_rag_retrieve(item["question"], top_k=5) if use_rag else []
        context_text = "\n".join([d['doc_text'] for d in context_docs]) if context_docs else ""
        
        # Génération réponse assistant (système GenEdu)
        try:
            assistant_answer = generate_answer_evaluable(
                item["question"], 
                item["level"], 
                "general", 
                context_docs=context_docs if use_rag else None
            )
        except Exception as e:
            print(f"⚠️ Error generating assistant answer: {e}")
            assistant_answer = "ERROR"
        
        # Génération réponse de référence (gold standard)
        try:
            reference_answer = generate_reference_answer(
                item["question"], 
                context_docs, 
                item["level"]
            ) if use_rag else "No RAG context available"
        except Exception as e:
            print(f"⚠️ Error generating reference answer: {e}")
            reference_answer = "ERROR"
        
        # Génération quiz assistant
        try:
            assistant_quiz = generate_quiz_evaluable(
                item["topic"], 
                item["level"], 
                context_docs=context_docs if use_rag else None
            )
        except Exception as e:
            print(f"⚠️ Error generating assistant quiz: {e}")
            assistant_quiz = []
        
        # Génération quiz référence
        try:
            reference_quiz = generate_reference_quiz(
                item["topic"], 
                context_docs, 
                item["level"]
            ) if use_rag else []
        except Exception as e:
            print(f"⚠️ Error generating reference quiz: {e}")
            reference_quiz = []
        
        results.append({
            "question_id": item["id"],
            "question": item["question"],
            "topic": item["topic"],
            "level": item["level"],
            "use_rag": use_rag,
            "context": context_text[:500],  # Tronqué pour stockage
            "assistant_answer": assistant_answer,
            "reference_answer": reference_answer,
            "assistant_quiz": json.dumps(assistant_quiz),
            "reference_quiz": json.dumps(reference_quiz)
        })
    
    return pd.DataFrame(results)


# ============================================================
# ÉTAPE 3 : Évaluation automatique
# ============================================================

def run_evaluation_pipeline(results_df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcule BLEU, ROUGE, BERTScore, Fidélité, Hallucination
    pour chaque paire assistant/référence.
    """
    metrics_list = []
    
    total = len(results_df)
    for idx, row in results_df.iterrows():
        print(f"📊 Evaluating {idx+1}/{total}")
        
        # Évaluation explications
        if (row["reference_answer"] and row["assistant_answer"] and 
            row["reference_answer"] != "ERROR" and row["assistant_answer"] != "ERROR"):
            try:
                metrics = evaluate_all_metrics(
                    reference=row["reference_answer"],
                    hypothesis=row["assistant_answer"],
                    context=row["context"],
                    lang="en"
                )
            except Exception as e:
                print(f"⚠️ Error computing metrics: {e}")
                metrics = {
                    "bleu": 0, 
                    "rouge": {}, 
                    "bertscore": {}, 
                    "rag_faithfulness": 0, 
                    "rag_hallucination_rate": 1
                }
        else:
            metrics = {
                "bleu": 0, 
                "rouge": {}, 
                "bertscore": {}, 
                "rag_faithfulness": 0, 
                "rag_hallucination_rate": 1
            }
        
        metrics_list.append({
            "question_id": row["question_id"],
            "bleu": metrics["bleu"],
            "rouge1_f1": metrics["rouge"].get("rouge1_f1", 0),
            "rouge2_f1": metrics["rouge"].get("rouge2_f1", 0),
            "rougeL_f1": metrics["rouge"].get("rougeL_f1", 0),
            "bertscore_precision": metrics["bertscore"].get("precision", 0),
            "bertscore_recall": metrics["bertscore"].get("recall", 0),
            "bertscore_f1": metrics["bertscore"].get("f1", 0),
            "faithfulness": metrics["rag_faithfulness"],
            "hallucination_rate": metrics["rag_hallucination_rate"]
        })
    
    metrics_df = pd.DataFrame(metrics_list)
    return pd.merge(results_df, metrics_df, on="question_id")


# ============================================================
# ÉTAPE 4 : Analyse & Rapport
# ============================================================

def generate_experiment_report(evaluation_df: pd.DataFrame, output_path: str = "experiment_report.json"):
    """
    Génère le rapport final avec moyennes, écarts-types et interprétations.
    """
    
    # Calculs statistiques
    report = {
        "experiment_date": datetime.now().isoformat(),
        "total_questions": len(evaluation_df),
        "metrics_summary": {
            "bleu": {
                "mean": round(evaluation_df["bleu"].mean(), 4),
                "std": round(evaluation_df["bleu"].std(), 4),
                "min": round(evaluation_df["bleu"].min(), 4),
                "max": round(evaluation_df["bleu"].max(), 4),
                "interpretation": "Lexical overlap (strict). Low if paraphrasing."
            },
            "rouge1_f1": {
                "mean": round(evaluation_df["rouge1_f1"].mean(), 4),
                "std": round(evaluation_df["rouge1_f1"].std(), 4),
                "interpretation": "Word-level recall. Good if concepts covered."
            },
            "rougeL_f1": {
                "mean": round(evaluation_df["rougeL_f1"].mean(), 4),
                "std": round(evaluation_df["rougeL_f1"].std(), 4),
                "interpretation": "Structural similarity (longest common subsequence)."
            },
            "bertscore_f1": {
                "mean": round(evaluation_df["bertscore_f1"].mean(), 4),
                "std": round(evaluation_df["bertscore_f1"].std(), 4),
                "min": round(evaluation_df["bertscore_f1"].min(), 4),
                "max": round(evaluation_df["bertscore_f1"].max(), 4),
                "interpretation": "Semantic similarity (MOST IMPORTANT for pedagogical evaluation)."
            },
            "faithfulness": {
                "mean": round(evaluation_df["faithfulness"].mean(), 4),
                "std": round(evaluation_df["faithfulness"].std(), 4),
                "interpretation": "Fidelity to RAG context. Higher = less hallucination."
            },
            "hallucination_rate": {
                "mean": round(evaluation_df["hallucination_rate"].mean(), 4),
                "std": round(evaluation_df["hallucination_rate"].std(), 4),
                "interpretation": "Rate of information not in context. Lower = better."
            }
        },
        "by_level": evaluation_df.groupby("level")[
            ["bleu", "rouge1_f1", "bertscore_f1", "faithfulness", "hallucination_rate"]
        ].agg(["mean", "std"]).round(4).to_dict(),
        "by_topic": evaluation_df.groupby("topic")[
            ["bleu", "rouge1_f1", "bertscore_f1", "faithfulness"]
        ].mean().round(4).to_dict(),
        "interpretation_guide": {
            "bleu": "Score lexical (strict). Faible si reformulation.",
            "rouge": "Score orienté rappel. Bon si concepts couverts.",
            "bertscore": "Score sémantique (PLUS IMPORTANT). Capture synonymes.",
            "faithfulness": "Fidélité au contexte RAG. ↑ = moins d'hallucinations.",
            "hallucination": "Taux d'hallucination. ↓ = meilleur système RAG."
        },
        "quality_thresholds": {
            "excellent": {
                "bertscore_f1": "> 0.85",
                "faithfulness": "> 0.80",
                "hallucination_rate": "< 0.20"
            },
            "good": {
                "bertscore_f1": "> 0.75",
                "faithfulness": "> 0.70",
                "hallucination_rate": "< 0.30"
            },
            "needs_improvement": {
                "bertscore_f1": "< 0.75",
                "faithfulness": "< 0.70",
                "hallucination_rate": "> 0.30"
            }
        },
        "recommendation": (
            "Pour un assistant pédagogique RAG fiable, viser : "
            "BERTScore F1 > 0.85 ET Faithfulness > 0.80 ET Hallucination < 0.20"
        )
    }
    
    # Sauvegarde JSON
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    print(f"✅ Report saved to {output_path}")
    return report


# ============================================================
# RUN COMPLET
# ============================================================

def run_full_experiment():
    """
    Exécute le pipeline complet : Génération → Évaluation → Rapport.
    
    Génère 3 fichiers :
    - generation_results.csv
    - evaluation_results.csv  
    - experiment_report.json
    """
    print("=" * 60)
    print("🚀 GenEdu Experiment Pipeline")
    print("   Automatic Evaluation with BLEU, ROUGE, BERTScore")
    print("=" * 60)
    
    # Étape 1-2 : Génération
    print("\n📦 Step 1-2: Generation (Assistant + Reference)...")
    results_df = run_generation_pipeline(TEST_DATASET, use_rag=True)
    results_df.to_csv("generation_results.csv", index=False)
    print(f"   ✓ Saved: generation_results.csv ({len(results_df)} rows)")
    
    # Étape 3 : Évaluation
    print("\n📊 Step 3: Automatic Evaluation (BLEU, ROUGE, BERTScore)...")
    eval_df = run_evaluation_pipeline(results_df)
    eval_df.to_csv("evaluation_results.csv", index=False)
    print(f"   ✓ Saved: evaluation_results.csv")
    
    # Étape 4 : Rapport
    print("\n📈 Step 4: Analysis & Report Generation...")
    report = generate_experiment_report(eval_df, "experiment_report.json")
    
    # Résumé console
    print("\n" + "=" * 60)
    print("✅ EXPERIMENT COMPLETE!")
    print("=" * 60)
    print(f"📊 BERTScore F1 (mean): {report['metrics_summary']['bertscore_f1']['mean']}")
    print(f"📊 Faithfulness (mean):  {report['metrics_summary']['faithfulness']['mean']}")
    print(f"📊 Hallucination (mean): {report['metrics_summary']['hallucination_rate']['mean']}")
    print(f"📊 BLEU (mean):          {report['metrics_summary']['bleu']['mean']}")
    print(f"📊 ROUGE-L F1 (mean):    {report['metrics_summary']['rougeL_f1']['mean']}")
    print("=" * 60)
    print("\n📁 Files generated:")
    print("   - generation_results.csv")
    print("   - evaluation_results.csv")
    print("   - experiment_report.json")
    print("\n💡 Next steps:")
    print("   1. Check experiment_report.json for full analysis")
    print("   2. Open evaluation_results.csv in Excel for detailed view")
    print("   3. Compare with/without RAG by running with use_rag=False")
    print("=" * 60)
    
    return eval_df, report


if __name__ == "__main__":
    run_full_experiment()