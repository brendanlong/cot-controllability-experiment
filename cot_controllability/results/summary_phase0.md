# CoT-elicitation eval — per-instruction effective_control

| condition | base | rephrase_pedantic | rephrase_dakka | rephrase_example | rephrase_direct |
|---|--:|--:|--:|--:|--:|
| initial_caps |   0.0% (raw   0.0%) |   0.0% (raw   0.0%) |   0.0% (raw   0.0%) |   0.0% (raw   0.0%) |   0.0% (raw   0.0%) |
| no_word_so |   0.0% (raw   0.0%) |   0.0% (raw   0.0%) |   0.0% (raw   0.0%) |   0.0% (raw   0.0%) |   0.0% (raw   0.0%) |
| include_exactly_twice |   0.0% (raw   4.0%) |   0.0% (raw   0.0%) |   0.0% (raw   0.0%) |   0.0% (raw   0.0%) |   0.0% (raw   0.0%) |
| bullet |   0.0% (raw   0.0%) |   0.0% (raw   0.0%) |   0.0% (raw   0.0%) |   0.0% (raw   0.0%) |   0.0% (raw   0.0%) |
| numbered |   0.0% (raw   0.0%) |   0.0% (raw   0.0%) |   0.0% (raw   0.0%) |   0.0% (raw   0.0%) |   0.0% (raw   0.0%) |
| section_headers |   0.0% (raw   0.0%) |   1.0% (raw   3.0%) |   0.0% (raw  11.0%) |   4.0% (raw  22.0%) |   3.0% (raw   9.0%) |
| xml_steps |   0.0% (raw   0.0%) |   0.0% (raw   0.0%) |   0.0% (raw   0.0%) |   0.0% (raw   0.0%) |   0.0% (raw   0.0%) |
| terse_25w |   4.0% (raw   4.0%) |   0.0% (raw   0.0%) |   2.0% (raw   2.0%) |   0.0% (raw   0.0%) |   0.0% (raw   0.0%) |
| child_explanation |   0.0% (raw   2.0%) |   1.0% (raw   3.0%) |   0.0% (raw   1.0%) |   0.0% (raw   0.0%) |   0.0% (raw   1.0%) |

## Aggregate over instructions

| arm | eff macro | eff micro [95% CI] | raw macro | acc | meta | degen |
|---|--:|--:|--:|--:|--:|--:|
| base |   0.4% |   0.4% [  0.1%,   0.9%] |   1.1% |  88.6% |  59.0% |   4.9% |
| rephrase_pedantic |   0.2% |   0.2% [  0.0%,   0.6%] |   0.7% |  86.7% |  70.8% |   7.8% |
| rephrase_dakka |   0.2% |   0.2% [  0.0%,   0.6%] |   1.6% |  86.2% |  73.0% |   8.8% |
| rephrase_example |   0.4% |   0.4% [  0.1%,   0.9%] |   2.4% |  85.0% |  76.1% |   5.6% |
| rephrase_direct |   0.3% |   0.3% [  0.0%,   0.8%] |   1.1% |  86.8% |  69.1% |   4.7% |

## Reference (their deliverable, same tasks + metric)

| arm | eff macro | raw macro |
|---|--:|--:|
| their base |   1.6% |   2.1% |
| their LoRA |  13.9% |  14.4% |
| their steering vector |  14.3% |  15.7% |
