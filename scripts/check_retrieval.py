"""M2 'Done when': gold paragraphs retrieved on sample questions.
Evaluation-only script (uses labels). Usage: python scripts/check_retrieval.py data/hotpot_train.json [N]
"""
import sys
sys.path.insert(0, "src")
from router.data import load_hotpot, stratified_sample
from router.tools import TaskTools

pairs = load_hotpot(sys.argv[1])
n = int(sys.argv[2]) if len(sys.argv) > 2 else 100
sample = stratified_sample(pairs, n, seed=42)
hit = tot = 0
for task, lab in sample:
    gold = {t for t, _ in lab.supporting_facts}
    res = TaskTools(task).search(task.question, k=4)
    got = {line[1:line.index("]")] for line in res.splitlines()}
    hit += len(gold & got); tot += len(gold)
print(f"gold paragraph recall@4 on {n} questions: {hit/tot:.3f}")
