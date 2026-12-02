# Unseen teacher–student lineage

This experiment uses the frozen contrastive encoder to rank candidate teacher
responses for the same prompt. Add a fifth teacher and distill a new student
from the original OLMo base with the original prompt pools and training settings.
The original students serve as controls for false assignments to the fifth teacher.

## Prepare the lineage

Run from the cluster checkout. This example uses a pinned Phi-3.5-mini-instruct
revision. `prepare-unseen-teacher` copies the existing prompts and original teacher
distillation responses into a separate run. Preflight checks model and tokenizer
access without downloading weights.

```bash
source jobs/00_setup_env.sh
python -m teacher_attr --config configs/research_budget_v1.yaml \
  prepare-unseen-teacher --output runs/ood_phi35 --teacher phi35 \
  --model microsoft/Phi-3.5-mini-instruct \
  --revision 2fe192450127e6a83f7441aef6e3ca586c338b77 \
  --identity-pattern '\bphi[- ]?3(?:\.5)?\b'
python -m teacher_attr --config runs/ood_phi35/unseen.yaml preflight
```

## Generate and distill

Submit each job after the previous one completes to respect the cluster queue
limit. In the same shell, define a submission function for the new configuration.

```bash
ood=runs/ood_phi35/unseen.yaml
submit_ood() {
  local job_name="$1"
  shift
  MODEL_CACHE_MODE=runtime JOB_CACHE_ROOT=/tmp REQUIRE_GPU=1 \
    bash scripts/submit_slurm.sh --job-name="$job_name" -- --config "$ood" "$@"
}
```

Generate the three teacher splits in order.

```bash
submit_ood phi-distill-train generate --role teachers --model phi35 --split distill_train
submit_ood phi-distill-val generate --role teachers --model phi35 --split distill_val
submit_ood phi-test generate --role teachers --model phi35 --split test
```

Run QC on the two distillation sets before submitting the student job. The
training QC preserves the original matched prompt exclusions. Review any new
flagged targets or length imbalance before distillation. If the training pool
needs additional exclusions, record both the original and additional prompt IDs
with `exclude-training` before freezing the exclusion manifest. Report any
resulting change to the number of examples used by the fifth student.

```bash
python -m teacher_attr --config "$ood" qc --split distill_train
python -m teacher_attr --config "$ood" qc --split distill_val
submit_ood phi-olmo-distill distill --teacher phi35 --seed 13 --amount 5000 --microbatch 1
```

Once distillation completes, generate responses from the new student on the
original held-out prompts.

```bash
submit_ood phi-olmo-test generate --role students --model phi35_seed13_n5000 --split test
```

## Score the frozen encoder

Use the +6k checkpoint as the reference. The scorer removes flagged prompts
from all five lineages together. It reports identification of the new student,
identification of the original students with four and five candidates, and false
assignments to the new teacher. TF-IDF retrieval fits its vocabulary on the
original encoder's training split and ranks the same candidates at test time.
The linear probe retains its four trained labels. Its accuracy is a separate
closed-set result.

```bash
ref=runs/encoder_expansion_12k/encoder_plus_6000
submit_ood phi-frozen-retrieval evaluate-unseen-teacher \
  --reference-config "$ref/encoder.yaml" \
  --checkpoint "$ref/models/joint_prompt_response_seed13/best.pt"
```

The run writes `runs/ood_phi35/evaluations/unseen_teacher/metrics.json` and
`predictions.jsonl`. Prompt intervals describe these fixed checkpoints. The
unseen-teacher result covers the one added lineage.

## Compare additional retrieval baselines

Run the same five-candidate test with pretrained ModernBERT, MiniLM, bag-of-words
cosine, and BERTScore. Pretrained ModernBERT uses the trained encoder's tokenizer,
input mode, prompt cap, and response budget. MiniLM uses its usual response-only
input. Bag-of-words fits the vocabulary on the four original teacher training
responses. The BERTScore audit records truncation at its token limit. Each method
sees the same retained prompts and all five candidate responses.

```bash
submit_ood phi-extra-baselines evaluate-unseen-teacher \
  --reference-config "$ref/encoder.yaml" \
  --checkpoint "$ref/models/joint_prompt_response_seed13/best.pt" \
  --name unseen_teacher_baselines \
  --methods frozen_cosine generic_cosine bow bertscore \
  --bertscore-overflow truncate
```

This writes `runs/ood_phi35/evaluations/unseen_teacher_baselines/` alongside the
original trained-cosine and TF-IDF report. Model downloads use the job's runtime
cache.

## Measure transfer at each encoder training size

Use the joint checkpoints from the original-data and +3k evaluations. Reuse the
existing +6k retrieval report. All three evaluations use the same test responses
from the five lineages and the same five candidate teachers. These jobs load local
checkpoints and run offline. Submit one at a time.

```bash
run_phi_scale() {
  local size="$1" config="$2" previous_eval="$3" checkpoint
  checkpoint=$(python3 - "$previous_eval/metrics.json" <<'PY'
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text())
encoder = report["encoders"]["trained"]
if encoder["config"]["objective"] != "joint" or not encoder["checkpoint"]:
    raise SystemExit("Expected a joint-training checkpoint in the previous evaluation")
print(encoder["checkpoint"])
PY
  ) || return
  MODEL_CACHE_MODE=offline REQUIRE_GPU=1 \
    bash scripts/submit_slurm.sh --partition=stud --qos=stud \
    --job-name="phi-retrieval-$size" \
    -- --config runs/ood_phi35/unseen.yaml evaluate-unseen-teacher \
    --reference-config "$config" --checkpoint "$checkpoint" \
    --name "unseen_teacher_$size" --methods trained_cosine
}

run_phi_scale base configs/research_budget_v1.yaml \
  runs/research_budget_v1/evaluations/primary_v2

three=runs/encoder_expansion_12k/encoder_plus_3000
run_phi_scale plus3k "$three/encoder.yaml" "$three/evaluations/plus3k_joint"
```

Read `unseen_teacher_base`, `unseen_teacher_plus3k`, and `unseen_teacher` (the
original +6k run) under `runs/ood_phi35/evaluations/`. Compare unseen-teacher
recall, false Phi assignments, and four- and five-candidate accuracy on the
original students. Confirm that the retained prompt count and excluded prompt IDs
are identical before comparing scores. These runs vary attribution encoder
training data size using the same students, rather than varying distillation data.
