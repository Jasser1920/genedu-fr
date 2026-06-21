#!/usr/bin/env python3
"""
quick_test.py
Test rapide en 30 secondes - vérifie les imports et les métriques de base.

Usage:
    cd Backend
    python quick_test.py
"""

print("🚀 GenEdu Quick Test")
print("=" * 50)

# Test 1: Imports
print("\n📦 Test 1: Vérification des imports...")
try:
    from metrics_engine import compute_bleu, compute_rouge, compute_faithfulness, compute_hallucination_rate
    print("   ✅ metrics_engine importé")
except Exception as e:
    print(f"   ❌ Erreur: {e}")
    exit(1)

# Test 2: Métriques simples
print("\n📊 Test 2: Calcul des métriques...")
ref = "Machine learning allows computers to learn from data."
hyp = "Machine learning enables computers to learn from data automatically."
ctx = "Machine learning is a field of AI that allows systems to learn from data."

bleu = compute_bleu(ref, hyp)
rouge = compute_rouge(ref, hyp)
faith = compute_faithfulness(hyp, ctx)
hallu = compute_hallucination_rate(hyp, ctx)

print(f"   BLEU:          {bleu:.4f}")
print(f"   ROUGE-1 F1:    {rouge['rouge1_f1']:.4f}")
print(f"   Faithfulness:  {faith:.4f}")
print(f"   Hallucination: {hallu:.4f}")

# Test 3: BERTScore
print("\n🧠 Test 3: BERTScore (peut prendre 1 min)...")
try:
    from metrics_engine import compute_bertscore
    bert = compute_bertscore([ref], [hyp], lang="en")
    print(f"   BERTScore F1:  {bert['f1']:.4f}")
    print("   ✅ BERTScore fonctionne!")
except Exception as e:
    print(f"   ❌ Erreur BERTScore: {e}")

print("\n" + "=" * 50)
print("✅ Quick Test terminé! Tout semble fonctionner.")
print("\nPour le test complet, exécutez: python test_genedu.py")