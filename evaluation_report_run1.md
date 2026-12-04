# Evaluation report

Model: minimaxai/minimax-m3.1-flash. Search: meaning (embeddings: nvidia/nemotron-3.5-embed-1b). Runs per meeting: 1.

## meeting_1_poor.txt
- Scores: [27] (expected [0, 40])
- Miss: MEDDIC metrics: expected False, got True
- Miss: MEDDIC decision_criteria: expected False, got True

## meeting_2_good.txt
- Scores: [98] (expected [80, 100])
- Miss: 1 flag(s) raised where the gold list is complete
- Miss: fact not extracted: six to eight weeks
- Miss: fact not extracted: fifteen to thirty thousand
- Miss: fact not extracted: in progress
- Miss: fact not extracted: english hindi and spanish
- Miss: fact not extracted: cloud account

## meeting_3_wrong_facts.txt
- Scores: [66] (expected [45, 79])
- Miss: MEDDIC decision_criteria: expected False, got True
- Audit: Fact verdict 'inaccurate' changed to 'unsupported' (no approved quote could be verified): How long would a pilot take, and what does it cost?
- Audit: Fact verdict 'inaccurate' changed to 'unsupported' (no approved quote could be verified): What about support after launch?
- Audit: Fact verdict 'inaccurate' changed to 'unsupported' (no approved quote could be verified): Is it secure, and are you ISO certified?

## Summary
- Score inside expected range:     100% (3 of 3 runs)
- Next-step level correct:         100%
- MEDDIC elements correct:         75%
- Known guardrail breaches found:  100% (recall)
- False guardrail flags:           1 across 1 runs with a complete gold list
- Known facts extracted:           75%
- Fact verdicts correct:           75% of all known facts, 100% of those extracted
- Quotes verified in source text:  100% (177 of 177)