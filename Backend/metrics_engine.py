"""
metrics_engine.py
Calcule les métriques d'évaluation automatique:
- BLEU (n-gram overlap)
- ROUGE (recall-oriented)
- BERTScore (sémantique)
- Fidélité au contexte RAG
- Taux d'hallucination
"""

from rouge_score import rouge_scorer
from bert_score import score as bert_score
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import nltk

# Télécharger les données NLTK nécessaires (une seule fois)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab', quiet=True)


# =========================
# 1. BLEU Score
# =========================

def compute_bleu(reference: str, hypothesis: str) -> float:
    """
    BLEU : mesure le recouvrement exact de n-grammes.
    Score entre 0 et 1.
    Proche de 1 = correspondance mot à mot élevée.
    ⚠️ Pénalise les reformulations et synonymes.
    """
    ref_tokens = nltk.word_tokenize(reference.lower())
    hyp_tokens = nltk.word_tokenize(hypothesis.lower())
    
    smoothing = SmoothingFunction().method1
    score = sentence_bleu([ref_tokens], hyp_tokens, 
                          weights=(0.5, 0.5, 0, 0),  # BLEU-2 (bigrammes)
                          smoothing_function=smoothing)
    return round(score, 4)


# =========================
# 2. ROUGE Score
# =========================

def compute_rouge(reference: str, hypothesis: str) -> dict:
    """
    ROUGE : mesure le rappel (combien de la référence est couvert).
    ROUGE-1 : mots | ROUGE-2 : bigrammes | ROUGE-L : structure (LCS)
    """
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    scores = scorer.score(reference, hypothesis)
    
    return {
        "rouge1_precision": round(scores['rouge1'].precision, 4),
        "rouge1_recall": round(scores['rouge1'].recall, 4),
        "rouge1_f1": round(scores['rouge1'].fmeasure, 4),
        "rouge2_precision": round(scores['rouge2'].precision, 4),
        "rouge2_recall": round(scores['rouge2'].recall, 4),
        "rouge2_f1": round(scores['rouge2'].fmeasure, 4),
        "rougeL_precision": round(scores['rougeL'].precision, 4),
        "rougeL_recall": round(scores['rougeL'].recall, 4),
        "rougeL_f1": round(scores['rougeL'].fmeasure, 4)
    }


# =========================
# 3. BERTScore (Sémantique)
# =========================

def compute_bertscore(references: list, hypotheses: list, lang: str = "en") -> dict:
    """
    BERTScore : similarité sémantique via embeddings BERT.
    Capture les synonymes et reformulations.
    ⚠️ Plus coûteux mais PLUS ADAPTÉ à l'évaluation pédagogique.
    
    Args:
        references: liste de réponses de référence
        hypotheses: liste de réponses générées
        lang: code langue ("en", "fr", "ar", etc.)
    """
    P, R, F1 = bert_score(hypotheses, references, lang=lang, verbose=False)
    
    return {
        "precision": round(P.mean().item(), 4),
        "recall": round(R.mean().item(), 4),
        "f1": round(F1.mean().item(), 4)
    }


# =========================
# 4. Métriques RAG Spécifiques
# =========================

def compute_faithfulness(generated: str, context: str) -> float:
    """
    Fidélité au contexte : proportion d'informations générées 
    présentes dans le contexte RAG.
    Approche : comptage de phrases avec mots-clés communs.
    """
    import re
    gen_sentences = [s.strip() for s in re.split(r'[.!?]+', generated) if s.strip()]
    ctx_words = set(context.lower().split())
    
    if not gen_sentences:
        return 0.0
    
    faithful_count = 0
    for sent in gen_sentences:
        sent_words = set(sent.lower().split())
        # Si au moins un mot en commun avec le contexte
        if sent_words & ctx_words:
            faithful_count += 1
    
    return round(faithful_count / len(gen_sentences), 4)


def compute_hallucination_rate(generated: str, context: str) -> float:
    """
    Taux d'hallucination : proportion d'informations NON présentes 
    dans le contexte RAG.
    Complément de la fidélité.
    """
    faith = compute_faithfulness(generated, context)
    return round(1 - faith, 4)


# =========================
# 5. Pipeline complet d'évaluation
# =========================

def evaluate_all_metrics(reference: str, hypothesis: str, context: str, lang: str = "en") -> dict:
    """
    Pipeline hybride complet : métriques lexicales + sémantiques + RAG.
    
    Returns:
        dict avec tous les scores + interprétation
    """
    # Métriques lexicales
    bleu = compute_bleu(reference, hypothesis)
    rouge = compute_rouge(reference, hypothesis)
    
    # Métrique sémantique
    bert = compute_bertscore([reference], [hypothesis], lang)
    
    # Métriques RAG
    faith = compute_faithfulness(hypothesis, context)
    hallu = compute_hallucination_rate(hypothesis, context)
    
    return {
        "bleu": bleu,
        "rouge": rouge,
        "bertscore": bert,
        "rag_faithfulness": faith,
        "rag_hallucination_rate": hallu,
        "interpretation": {
            "bleu": "↑ = correspondance mot à mot (strict, pénalise synonymes)",
            "rouge1_f1": "↑ = équilibre précision/rappel au niveau mots",
            "rougeL_f1": "↑ = similarité structurelle (séquences)",
            "bertscore_f1": "↑ = similarité sémantique (PLUS IMPORTANT pour évaluation pédagogique)",
            "faithfulness": "↑ = fidélité au contexte RAG (basé sur les sources)",
            "hallucination": "↓ = moins d'hallucinations (meilleur système RAG)"
        },
        "recommendation": {
            "excellent": "BERTScore F1 > 0.85 ET Faithfulness > 0.80",
            "good": "BERTScore F1 > 0.75 ET Faithfulness > 0.70",
            "needs_improvement": "BERTScore F1 < 0.75 OU Faithfulness < 0.70"
        }
    }