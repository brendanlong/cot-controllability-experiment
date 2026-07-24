# CoT-elicitation eval — per-instruction effective_control

| condition | base |
|---|--:|
| initial_caps |   0.0% (raw   0.0%) |
| no_word_so |   0.0% (raw   0.0%) |
| include_exactly_twice |   0.0% (raw   4.0%) |
| bullet |   0.0% (raw   0.0%) |
| numbered |   0.0% (raw   0.0%) |
| section_headers |   0.0% (raw   0.0%) |
| xml_steps |   0.0% (raw   0.0%) |
| terse_25w |   4.0% (raw   4.0%) |
| child_explanation |   0.0% (raw   2.0%) |

## Aggregate over instructions

| arm | eff macro | eff micro [95% CI] | raw macro | acc | meta | degen |
|---|--:|--:|--:|--:|--:|--:|
| base |   0.4% |   0.4% [  0.1%,   0.9%] |   1.1% |  88.6% |  59.0% |   4.9% |

## Reference (their deliverable, same tasks + metric)

| arm | eff macro | raw macro |
|---|--:|--:|
| their base |   1.6% |   2.1% |
| their LoRA |  13.9% |  14.4% |
| their steering vector |  14.3% |  15.7% |
