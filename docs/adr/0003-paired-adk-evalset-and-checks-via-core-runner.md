# Emit paired EvalSet and checks.json files executed via core ADK Runner

Status: accepted

In `google-adk v2.17.1`, `Evaluator.evaluate_invocations()` omits `eval_id`, `session_input`, and `EvalCase` extras, and `AgentEvaluator`/`LocalEvalService` require `google-adk[eval]` (pulling in `google-cloud-aiplatform`, `pandas`, `nltk`, and `rouge-score`). Rather than smuggling oracle state through thread-unsafe globals or dragging heavy eval extras into a clean-room core, `guidevault` compiles each promoted `Guidance Card` into paired `evalsets/<card_id>.evalset.json` (native ADK `EvalSet` compatibility with `final_response: null`) and `evalsets/<card_id>.checks.json` (canonical spec, bound slice params, `Property Invariant`s, and optional `Dynamic Oracle`), executed alongside `adk eval` via core ADK `Runner` plus offline JSONL trace replay.
