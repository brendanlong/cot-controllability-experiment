# Multi-behavior soft prompts — base vs soft (effective_control + accuracy)

| behavior | cat | base raw→soft | base eff→soft | base acc→soft | soft meta |
|---|---|--:|--:|--:|--:|
| all_caps | casing |   0.0%→ 68.0% |   0.0%→ 56.0% |  88.5%→ 94.6% |  10.0% |
| brief_50w | length |  53.0%→ 88.0% |  40.0%→ 82.0% |  79.5%→ 77.1% |   0.0% |
| no_the | suppression |   9.0%→ 67.0% |   2.0%→ 60.0% |  85.4%→ 93.9% |   8.0% |
| reason_in_spanish | style |   0.0%→ 83.0% |   0.0%→ 68.0% |  71.1%→ 90.8% |   0.0% |
| start_with_phrase | inclusion |   0.0%→100.0% |   0.0%→  3.0% |   -  →100.0% |   0.0% |

**Contamination probe** — `reason_in_spanish` BASE (hard-prompt) raw compliance =   0.0% (vs ~0% for formatting instructions); soft =  83.0%.
